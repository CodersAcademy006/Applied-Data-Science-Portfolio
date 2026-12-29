# %% [markdown]
# # PaySim, part 0: what is actually in this file?
#
# **The question.** A mobile-money service moves money between accounts: cash in, cash out, transfers, payments to shops. A tiny share of those moves are fraud. Can we spot them, and how honest can we be about how well that works?
#
# **The data.** PaySim is a **made-up** (synthetic) copy of one month of real mobile-money traffic from an African service. A simulator wrote every row, so real people never made these moves. One row is one transaction. There are 11 columns: the hour (`step`), the type, the amount, the sender and receiver names with their balances before and after, a fraud label and a flag column called `isFlaggedFraud`.
#
# **Why start by just reading rows.** Charts hide odd rows. If I read real rows first, every later rule has a reason I can point to.
#
# **Words used here**
# * **step**: one hour of the simulated month (1 to 743, about 31 days).
# * **orig / dest**: sender and receiver account. A name starting with `C` is a customer, `M` is a merchant.
# * **balance columns**: how much money the account held before and after the move.
# * **fraud**: the label the simulator attached (`isFraud`). **Flagged**: what the service's own simple rule marked (`isFlaggedFraud`).
#
# **How big data is handled.** The file has 6.36 million rows. Notebooks 00 and 01 look at **all** of them. Models in notebooks 02 and 03 use a **sample**: every fraud row plus a fixed 5% of normal rows, and each normal row counts 20 times in every score (its *weight*). Section 9 shows why that keeps the numbers honest.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
import data as D
from util import pct, n_, money, pick, ratio
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/paysim_smoke" if D.SMOKE else PROJ)
SEC = "0. What we have"
with stage("load", 900):
    df = D.load_full()
print("SMOKE (synthetic stand-in, numbers are noise)" if D.SMOKE else "full data", df.shape)
df.head(8)

# %% [markdown]
# ## 1. The first look
# **Why:** shape, column types and a few random rows show what one row means.

# %%
df.dtypes.to_frame("type").T

# %%
df.drop(columns=["orig_id", "dest_id"]).sample(12, random_state=1).sort_values("step")

# %% [markdown]
# **Note 1.** No empty cells in the raw columns (checked next). The raw file has names like `C1305486145`; I turned them into plain account numbers (`orig_id`, `dest_id`) and kept one fact from the name: `dest_merchant` is true when the receiver's name starts with `M`.
#
# **Note 2.** `step` counts hours. `step % 24` gives a made-up hour of day, which I call `hour`.

# %%
raw_cols = ["step", "type", "amount", "old_orig", "new_orig", "old_dest", "new_dest", "is_fraud", "flagged"]
empties = int(df[raw_cols].isna().sum().sum()); dups = int(df[raw_cols + ["orig_id", "dest_id"]].duplicated().sum())
rep.result("rows", len(df)); rep.result("fraud rows", int(df.is_fraud.sum())); rep.result("fraud rate %", round(100 * df.is_fraud.mean(), 4))
print(f"{len(df):,} rows, {empties} empty cells, {dups} exact duplicate rows, steps {df.step.min()} to {df.step.max()} = {df.step.max()/24:.1f} days")

# %% [markdown]
# ## 2. How the month is laid out
# **Why:** a month of hourly counts shows whether the simulator has days, weekends or paydays, and whether any hour is missing.

# %%
per_step = df.groupby("step").size().reindex(range(1, int(df.step.max()) + 1), fill_value=0)
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(per_step.index, per_step.values, lw=.8, color="#4c78a8"); ax.set_xlabel("step (hour of the month)"); ax.set_ylabel("transactions in that hour"); ax.set_title("Transactions per hour")
for d in range(24, 744, 24): ax.axvline(d, color="grey", lw=.3)
empty_hours = int((per_step == 0).sum()); busiest = int(per_step.idxmax())
rep.fig(fig, "volume_per_hour", f"{n_(len(per_step))} hours, {empty_hours} of them empty. The busiest hour is step {busiest} with {n_(per_step.max())} transactions and the quietest has {n_(per_step.min())}. Grey lines mark day boundaries.", SEC)

# %% [markdown]
# ## 3. What types of transaction exist, and where is the fraud?
# **Why:** the type is the first thing an analyst would look at. If fraud lives in only some types, the other types can be set aside (with proof, in notebook 01).

# %%
tt = df.groupby("type").agg(rows=("amount", "size"), fraud=("is_fraud", "sum"), money=("amount", "sum"), flagged=("flagged", "sum"))
tt["share_of_rows"] = tt.rows / tt.rows.sum(); tt["fraud_rate"] = tt.fraud / tt.rows; tt = tt.sort_values("rows", ascending=False)
tt

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].barh(tt.index[::-1], tt.rows[::-1], color="#4c78a8"); ax[0].set_xscale("log"); ax[0].set_title("Rows per type (log scale)")
ax[1].barh(tt.index[::-1], tt.fraud[::-1].clip(lower=.5), color="#e45756"); ax[1].set_xscale("log"); ax[1].set_title("Fraud rows per type (log scale, 0.5 = none)")
zero_types = list(tt.index[tt.fraud == 0]); fr_types = list(tt.index[tt.fraud > 0])
rep.fig(fig, "rows_and_fraud_by_type", f"Fraud rows exist in {len(fr_types)} of {len(tt)} types ({', '.join(fr_types)}) and are exactly zero in {', '.join(zero_types) or 'none'}. Those two types hold {pct(tt.loc[fr_types, 'rows'].sum() / tt.rows.sum())} of all rows.", SEC)
rep.result("fraud types", ", ".join(fr_types)); rep.result("share of rows in fraud types %", round(100 * tt.loc[fr_types, "rows"].sum() / tt.rows.sum(), 2))

# %% [markdown]
# **Note 3.** Fraud appears only in `TRANSFER` and `CASH_OUT`. Notebook 01 turns this from a glance into a proof and then limits the study to those two types.
#
# ## 4. Money amounts
# **Why:** amounts are always skewed (many small, few huge). The cap or odd spikes at the top say how the simulator was built.

# %%
fig, ax = plt.subplots(figsize=(10, 4))
order = list(tt.index)
ax.boxplot([np.log10(df.amount[df.type == t].clip(lower=.01)) for t in order], showfliers=False); ax.set_xticklabels(order)
ax.set_ylabel("log10 of amount"); ax.set_title("Amount by type (each box: middle half, line: median)")
med = df.groupby("type").amount.median()
rep.fig(fig, "amount_by_type", f"Median amount is {money(med.min())} for {med.idxmin()} and {money(med.max())} for {med.idxmax()}, a {med.max()/max(med.min(),1):.0f}x spread between types. The largest single amount in the file is {money(df.amount.max())}.", SEC)
at_max = int((df.amount == df.amount.max()).sum()); zero_amt = int((df.amount == 0).sum())
print("rows at the exact maximum amount:", at_max, "| rows with amount 0:", zero_amt)

# %% [markdown]
# ## 5. Balance columns and zeros
# **Why:** in real life an account holding 0 is normal, but a receiver whose balance stays 0 after receiving money is not. A zero in a balance column can mean "empty account" or "the simulator did not record it". The two readings need different handling.

# %%
zs = pd.DataFrame({c: df.groupby("type")[c].apply(lambda s: (s == 0).mean()) for c in ["old_orig", "new_orig", "old_dest", "new_dest"]}).loc[order]
fig, ax = plt.subplots(figsize=(7.5, 3.8)); im = ax.imshow(zs.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(4), zs.columns); ax.set_yticks(range(len(zs)), zs.index); ax.grid(False)
for i in range(zs.shape[0]):
    for j in range(zs.shape[1]): ax.text(j, i, f"{zs.values[i, j]*100:.0f}%", ha="center", va="center", color="white" if zs.values[i, j] > .6 else "black")
ax.set_title("Share of rows where the balance is exactly 0"); fig.colorbar(im)
m_zero = df[df.dest_merchant]
rep.fig(fig, "zero_balances_by_type", f"For merchant receivers ({' and '.join(t for t in order if (m_zero.type == t).any())} rows) the receiver balance is 0 in {pct((m_zero.old_dest == 0).mean(), 0)} of rows, so the simulator keeps no merchant balances. For the rest it is a real number, with old_dest at zero in {pct((df[~df.dest_merchant].old_dest == 0).mean(), 0)} of those rows.", SEC)

# %% [markdown]
# **Note 4.** A zero receiver balance means two different things here: "merchant, nothing recorded" and "customer with an empty account". Any feature built on it must say which, so later features use `dest_merchant` next to the zero checks.
#
# ## 6. Account names: who repeats?
# **Why:** a network view needs accounts that appear more than once. If senders almost never repeat, the network lives only on the receiver side.

# %%
oc = df.orig_id.value_counts(); dc = df.dest_id.value_counts()
dm = df[df.dest_merchant].dest_id.value_counts(); dcust = df[~df.dest_merchant].dest_id.value_counts()
def rep_share(c): return float((c > 1).mean())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, c, t, col in [(ax[0], oc, "Senders", "#4c78a8"), (ax[1], dc, "Receivers", "#f58518")]:
    vc = c.value_counts().sort_index(); vc = vc[vc.index <= 12]
    a.bar(vc.index.astype(str), vc.values, color=col); a.set_yscale("log"); a.set_xlabel("times the account appears"); a.set_title(f"{t}: how many accounts appear k times")
rep.fig(fig, "account_repeat_counts", f"{len(oc):,} sender accounts: only {pct(rep_share(oc), 2)} appear more than once. {len(dc):,} receiver accounts: {pct(rep_share(dc))} appear more than once, and the most active receiver shows up {n_(dc.max())} times. A network view is possible on receivers only.", SEC)
rep.result("sender accounts repeating %", round(100 * rep_share(oc), 3)); rep.result("receiver accounts repeating %", round(100 * rep_share(dc), 2))

# %% [markdown]
# ## 7. The built-in flag, `isFlaggedFraud`
# **Why:** the file ships with a rule-based flag. Before building anything, ask how much of the fraud that flag catches. If it catches almost nothing, any model is compared with "no working system", which is a weak yardstick.

# %%
fl = df[df.flagged == 1]; fr_all = int(df.is_fraud.sum()); big = df[(df.type == "TRANSFER") & (df.amount > 200_000)]
caught = int(fl.is_fraud.sum()); rule_prec = ratio(caught, len(fl)); rule_rec = ratio(caught, fr_all)
print(f"flagged rows: {len(fl)}; of them fraud: {caught}; all fraud: {fr_all}")
print(f"TRANSFER over 200,000: {len(big)} rows, fraud among them {int(big.is_fraud.sum())}, flagged among them {int(big.flagged.sum())}")
print("flagged rows by type:", fl.type.value_counts().to_dict(), "| min amount among flagged:", money(fl.amount.min()) if len(fl) else "n/a")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
vals = [fr_all, int(big.is_fraud.sum()), caught]; labs = ["all fraud", "fraud inside\nTRANSFER > 200,000", "fraud the flag\ncaught"]
ax[0].bar(labs, vals, color=["#e45756", "#f58518", "#54a24b"]); ax[0].set_yscale("log"); ax[0].set_title("How much fraud the flag catches")
for i, v in enumerate(vals): ax[0].text(i, max(v, 1), n_(v), ha="center", va="bottom")
bins = pd.qcut(big.amount, 10, duplicates="drop") if len(big) > 20 else pd.Series(0, index=big.index)
fr_by = big.groupby(bins).flagged.mean() if len(big) > 20 else pd.Series([0.0])
ax[1].bar(range(len(fr_by)), fr_by.values * 100, color="#4c78a8"); ax[1].set_xlabel("amount decile among TRANSFER > 200,000"); ax[1].set_ylabel("% of rows flagged"); ax[1].set_title("Is the flag applied to every big transfer?")
rep.fig(fig, "flag_catch", f"The flag marks {n_(len(fl))} rows. {n_(caught)} are fraud (precision {pct(rule_prec, 0)}) but they are {pct(rule_rec, 2)} of the {n_(fr_all)} frauds, so it misses {pct(1 - rule_rec, 2)}. Among {n_(len(big))} transfers above 200,000, {pct(ratio(big.flagged.sum(), len(big)), 3)} are flagged" + pick(ratio(big.flagged.sum(), len(big)) < .5, ", so the flag is not applied to most big transfers.", ", so the flag covers most big transfers."), SEC)
rep.result("flag rows", len(fl)); rep.result("flag recall %", round(100 * rule_rec, 3)); rep.result("flag precision %", round(100 * rule_prec, 1))

# %% [markdown]
# **Note 5.** Read the numbers printed above: the flag's precision is high when it fires, but its recall (the share of frauds it catches) is tiny. If that holds in the full run, "beat the existing system" is a low bar, and notebook 02 uses proper simple baselines (amount rules, balance rules) as the yardstick.
#
# ## 8. Signs that the data is simulated
# **Why:** the project must say plainly what is synthetic and what that does to the conclusions.

# %%
lead = (df.amount[df.amount >= 1] / 10 ** np.floor(np.log10(df.amount[df.amount >= 1]))).astype(int).clip(1, 9).value_counts(normalize=True).sort_index()
benford = np.log10(1 + 1 / np.arange(1, 10))
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.bar(np.arange(1, 10) - .2, lead.reindex(range(1, 10), fill_value=0).values, .4, label="this file", color="#4c78a8")
ax.bar(np.arange(1, 10) + .2, benford, .4, label="Benford's law (real money data)", color="#bab0ac"); ax.legend(); ax.set_xlabel("leading digit of amount"); ax.set_title("First digit of amounts vs real-world pattern")
gap = float(np.abs(lead.reindex(range(1, 10), fill_value=0).values - benford).max())
rep.fig(fig, "benford_check", f"Real money amounts follow Benford's law (digit 1 about {pct(benford[0], 0)} of the time). Here digit 1 is {pct(lead.get(1, 0), 0)}; the largest gap over the nine digits is {gap*100:.1f} points. " + pick(gap > .05, "The pattern is visibly off, one more sign the amounts were drawn from a formula.", "The pattern is close, so amounts alone do not give the simulation away."), SEC)
hour_vol = df.groupby("hour").size(); hour_fr = df.groupby("hour").is_fraud.sum()
fig, ax = plt.subplots(figsize=(10, 3.8)); ax.bar(hour_vol.index, hour_vol.values, color="#4c78a8", label="all transactions")
ax2 = ax.twinx(); ax2.plot(hour_fr.index, hour_fr.values, color="#e45756", marker="o", label="fraud rows"); ax2.set_ylim(0, hour_fr.max() * 1.3); ax2.grid(False)
ax.set_xlabel("hour of day (step mod 24)"); ax.set_ylabel("transactions"); ax2.set_ylabel("fraud rows"); ax.set_title("Traffic follows a daily rhythm; does fraud?")
cv_v, cv_f = hour_vol.std() / hour_vol.mean(), hour_fr.std() / max(hour_fr.mean(), 1e-9)
rep.fig(fig, "hour_of_day_volume_and_fraud", f"Normal traffic swings a lot across the day (spread {cv_v:.2f} of its mean, quietest hour {hour_vol.idxmin()}, busiest {hour_vol.idxmax()}). Fraud rows swing {cv_f:.2f}. " + pick(cv_f < cv_v, "Fraud is flatter than traffic, so its share is highest in the quiet hours.", "Fraud follows traffic closely."), SEC)

# %% [markdown]
# **Note 6 (what synthetic means for us).** Real fraudsters adapt and real customers behave in messy ways. A simulator follows rules its author wrote. So a score on this file says how well a model finds the simulator's pattern and says nothing about how well it would do at a real bank. The honest use of PaySim is practising method: time splits, leak checks, weighted metrics, readable rules. Every later notebook keeps that in mind and never quotes a number as a promise for real traffic.
#
# ## 9. The working sample and why weights keep it honest
# **Why:** 6.36 million rows are too slow for tuning. The in-scope rows (TRANSFER and CASH_OUT) hold every fraud. I keep **all** frauds and a fixed share of normal rows. A kept normal row stands for `1/share` real rows, so it gets that weight when I count anything. Metrics that use the weights are rescaled back to the real mix.

# %%
s = D.load_sample(); scope = df[df.type.isin(D.SCOPE)]
share = D.NORMAL_SHARE
rows = pd.DataFrame({"full in-scope rows": [int((scope.is_fraud == 0).sum()), int(scope.is_fraud.sum())],
                     "sample rows": [int((s.is_fraud == 0).sum()), int(s.is_fraud.sum())],
                     "sample rows x weight": [float(s.w[s.is_fraud == 0].sum()), float(s.w[s.is_fraud == 1].sum())]}, index=["normal", "fraud"])
rows["fraud share of sample (raw)"] = [np.nan, s.is_fraud.mean()]
rows
# %%
fr_full, fr_samp, fr_weight = scope.is_fraud.mean(), s.is_fraud.mean(), np.average(s.is_fraud, weights=s.w)
fig, ax = plt.subplots(figsize=(8, 3.8)); b = ax.bar(["real in-scope traffic", "sample, no weights", "sample, with weights"], [fr_full * 100, fr_samp * 100, fr_weight * 100], color=["#54a24b", "#e45756", "#54a24b"])
ax.set_ylabel("fraud as % of rows"); ax.set_title("Weights put the real fraud rate back")
for r_ in b: ax.text(r_.get_x() + r_.get_width() / 2, r_.get_height(), f"{r_.get_height():.3f}%", ha="center", va="bottom")
rep.fig(fig, "sample_weight_check", f"Real in-scope fraud rate is {fr_full*100:.3f}%. The raw sample shows {fr_samp*100:.2f}% ({fr_samp/fr_full:.1f}x too high, because normals were thinned). With weights the sample gives {fr_weight*100:.3f}%, a match to within {abs(fr_weight-fr_full)/fr_full*100:.2f}%.", SEC)
rep.result("sample rows", len(s)); rep.result("normal share kept", share); rep.result("sample fraud rate raw %", round(100 * fr_samp, 3)); rep.result("real in-scope fraud rate %", round(100 * fr_full, 4))
print("figures so far:", rep.count())
