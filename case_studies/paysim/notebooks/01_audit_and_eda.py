# %% [markdown]
# # PaySim, part 1: audit, written-down guesses, and a leak hunt
#
# **Plan.** Notebook 00 read raw rows. Here I (1) write ten guesses **before** testing any of them, (2) test each one in code and let the numbers decide, and (3) hunt for columns that give the answer away.
#
# **My guesses (written before looking at any chart)**
# | # | Guess | What would prove me wrong |
# |---|---|---|
# | H1 | Fraud lives only in `TRANSFER` and `CASH_OUT` | one fraud row in any other type |
# | H2 | A fraudster empties the sender's account: the amount equals the old balance and the new balance is 0 | most fraud rows keep money in the sender account |
# | H3 | Sender books add up for normal rows: old balance minus amount equals new balance | normal rows often disagree |
# | H4 | Fraud receivers show books that do not add up (money arrives but their balance does not rise) | fraud and normal receivers look the same |
# | H5 | Fraud share is higher at night, when normal traffic is thin | the same share in every hour |
# | H6 | Fraud rows per hour stay flat while normal traffic rises and falls | fraud counts follow traffic |
# | H7 | Fraud amounts are larger than normal ones, and there is a cap near 10 million | no gap or no spike at the top |
# | H8 | Fraud receivers are reused ("mule" accounts) so their past activity is higher | same history as normal receivers |
# | H9 | A receiver that had a confirmed fraud 24+ hours ago is far likelier to receive another | no lift |
# | H10 | At least one column alone separates fraud so well that a model using it would look perfect for the wrong reason | no single column above 0.9 |

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score
from reportkit import Report, stage
import data as D
from features import add_model_cols, feats, GROUPS
from util import pct, n_, money, pick, ratio, wilson
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/paysim_smoke" if D.SMOKE else PROJ)
SEC = "1. Audit and guesses"; V = []          # verdict log: (id, guess, evidence, verdict)
def log(h, guess, evidence, ok): V.append((h, guess, evidence, "confirmed" if ok else "rejected")); print(f"{h}: {'CONFIRMED' if ok else 'REJECTED'} | {evidence}")
BLUE, RED, GREY = "#4c78a8", "#e45756", "#bab0ac"
with stage("load", 900):
    df = D.load_full()
print("SMOKE (synthetic)" if D.SMOKE else "full data", len(df))

# %% [markdown]
# ## H1. Where does fraud live?
# **Why:** if fraud sits in two types, every other type can leave the study. To make that a proof and not a glance, I compare the real fraud counts per type with what we would see if fraud were spread over types in proportion to their size (a chi-square test; a tiny p-value means the spread is not proportional).

# %%
tt = df.groupby("type").agg(rows=("is_fraud", "size"), fraud=("is_fraud", "sum")); tt["rate"] = tt.fraud / tt.rows
exp = tt.rows / tt.rows.sum() * tt.fraud.sum(); chi, pval, *_ = chi2_contingency(np.array([tt.fraud, tt.rows - tt.fraud]))
out_scope = int(tt.loc[~tt.index.isin(D.SCOPE), "fraud"].sum()); in_scope_rows = int(tt.loc[tt.index.isin(D.SCOPE), "rows"].sum())
tt["expected_if_spread_evenly"] = exp.round(1); print(tt); print("chi2 p-value:", pval)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9)); o = tt.sort_values("rate", ascending=False)
lo = [wilson(k, n)[0] for k, n in zip(o.fraud, o.rows)]; hi = [wilson(k, n)[1] for k, n in zip(o.fraud, o.rows)]
ax[0].bar(o.index, o.rate * 100, yerr=[(o.rate - lo) * 100, (np.array(hi) - o.rate) * 100], color=BLUE, capsize=3); ax[0].set_ylabel("fraud % of rows in the type"); ax[0].set_title("Fraud rate by type (95% range)")
x = np.arange(len(o)); ax[1].bar(x - .2, o.fraud.clip(lower=.5), .4, color=RED, label="actual"); ax[1].bar(x + .2, o.expected_if_spread_evenly.clip(lower=.5), .4, color=GREY, label="expected if spread evenly")
ax[1].set_xticks(x, o.index); ax[1].set_yscale("log"); ax[1].legend(); ax[1].set_title("Fraud rows: actual vs even spread (log)")
log("H1", "fraud only in TRANSFER/CASH_OUT", f"{out_scope} fraud rows outside the two types; in-scope rows are {pct(in_scope_rows / len(df))} of the file; chi-square p={pval:.2g}", out_scope == 0)
rep.fig(fig, "scope_proof", f"{out_scope} of {n_(tt.fraud.sum())} fraud rows sit outside {', '.join(D.SCOPE)}, so limiting the study to those two types (only {pct(in_scope_rows / len(df))} of the rows) loses {n_(out_scope)} frauds. Fraud rate is {pct(tt.rate.max(), 2)} in {tt.rate.idxmax()}, {pct(tt.loc['CASH_OUT','rate'] if 'CASH_OUT' in tt.index else 0, 2)} in CASH_OUT, and the spread is far from even (p={pval:.2g}).", SEC)
rep.result("H1 frauds outside scope", out_scope)

# %% [markdown]
# **Decision.** From here, every number is for `TRANSFER` and `CASH_OUT` rows only. That is the same slice the sample (notebook 00, section 9) was drawn from. I add the derived columns now: `err_orig` and `err_dest` are the difference between what the books should say and what they say (0 means the books add up).

# %%
sc = add_model_cols(df[df.type.isin(D.SCOPE)]); fraud, norm = sc[sc.is_fraud == 1], sc[sc.is_fraud == 0]
print(len(sc), "in-scope rows,", len(fraud), "fraud")

# %% [markdown]
# ## H2. Does fraud empty the sender's account?
# **Why:** the simplest story of account takeover: take everything. If true, "amount equals the old balance" is a strong signal, and also a warning sign that the label was built from it.

# %%
tab = sc.groupby(["type", "is_fraud"]).agg(n=("amount", "size"), emptied=("emptied", "mean"), amount_eq_old=("amount_eq_old", "mean"), old_zero=("old_orig", lambda s: (s == 0).mean())).round(3); tab
# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9)); piv = sc.groupby(["type", "is_fraud"]).amount_eq_old.mean().unstack()
piv.plot.bar(ax=ax[0], color=[BLUE, RED], rot=0); ax[0].set_ylabel("share of rows"); ax[0].set_title("Amount equals the sender's old balance"); ax[0].legend(["normal", "fraud"])
piv2 = sc.groupby(["type", "is_fraud"]).old_orig.apply(lambda s: (s == 0).mean()).unstack(); piv2.plot.bar(ax=ax[1], color=[BLUE, RED], rot=0); ax[1].set_title("Sender's old balance is already 0"); ax[1].legend(["normal", "fraud"])
eq_f, eq_n = fraud.amount_eq_old.mean(), norm.amount_eq_old.mean()
log("H2", "fraud empties the sender", f"amount == old balance in {pct(eq_f)} of fraud rows and {pct(eq_n, 2)} of normal rows", eq_f > .5)
rep.fig(fig, "sender_emptied", f"In {pct(eq_f)} of fraud rows the amount equals the sender's whole old balance; among normal rows that happens {pct(eq_n, 2)} of the time. " + pick(eq_f > .5, "Draining the account is the typical fraud move in this simulator.", "Draining is not the typical fraud move."), SEC)

# %% [markdown]
# ## H3 and H4. Do the books add up?
# **Why:** in a sound ledger, `old balance - amount = new balance` for the sender and `old + amount = new` for the receiver. Where the books break, either the simulator skipped an update or something odd happened. Breaks that line up with the fraud label are a leak candidate, because a real system would not know the label yet.

# %%
def sl(x): return np.sign(x) * np.log10(1 + np.abs(x))
for col, name, fid in [("err_orig", "Sender: old - amount - new", "sender_books_gap"), ("err_dest", "Receiver: old + amount - new", "receiver_books_gap")]:
    fig, ax = plt.subplots(figsize=(10, 3.9)); b = np.linspace(-9, 9, 73)
    ax.hist(sl(norm[col]), bins=b, density=True, alpha=.65, color=BLUE, label="normal"); ax.hist(sl(fraud[col]), bins=b, density=True, alpha=.65, color=RED, label="fraud")
    ax.set_xlabel("signed log10 of the gap (0 = books add up)"); ax.set_ylabel("density"); ax.legend(); ax.set_title(name)
    z_n, z_f = (norm[col].abs() < .01).mean(), (fraud[col].abs() < .01).mean()
    if col == "err_orig":
        log("H3", "sender books add up for normal rows", f"{pct(z_n)} of normal rows have a zero gap; fraud {pct(z_f)}", z_n > .8)
        cap = f"Sender books add up in {pct(z_n)} of normal rows and {pct(z_f)} of fraud rows. " + pick(z_n > .8, "Normal ledgers are consistent.", "Even normal rows often break the sender rule (cash-in rows and rows with a missing old balance explain part of it).")
    else:
        log("H4", "fraud receivers have broken books", f"receiver gap is zero for {pct(z_f)} of fraud rows against {pct(z_n)} of normal rows", z_f < z_n - .2)
        cap = f"Receiver books add up in {pct(z_n)} of normal rows and {pct(z_f)} of fraud rows. " + pick(z_f < z_n - .2, "Fraud receivers break the books far more often, a clean signal that a real bank would not have in the same form.", "Fraud and normal receivers break the books about equally.")
    rep.fig(fig, fid, cap, SEC)

# %%
sm = sc.sample(min(25_000, len(sc)), random_state=0); sm = pd.concat([sm, fraud.sample(min(1500, len(fraud)), random_state=0)])
fig, ax = plt.subplots(figsize=(7, 6))
for c, col, lab in [(0, BLUE, "normal"), (1, RED, "fraud")]:
    d = sm[sm.is_fraud == c]; ax.scatter(sl(d.err_orig), sl(d.err_dest), s=5, alpha=.35, color=col, label=lab)
ax.set_xlabel("sender gap (signed log10)"); ax.set_ylabel("receiver gap (signed log10)"); ax.legend(markerscale=3); ax.set_title("Balance mismatch scatter (all frauds up to 1,500 plus a random 25,000 normals)")
mis = sc.assign(mis=(sc.err_orig.abs() > .01) | (sc.err_dest.abs() > .01)).groupby("is_fraud").mis.mean()
rep.fig(fig, "balance_mismatch_scatter", f"Rows where either ledger breaks: {pct(mis.get(0, 0))} of normal and {pct(mis.get(1, 0))} of fraud. In the picture the fraud points occupy {pick(abs(mis.get(1,0)-mis.get(0,0))>.2, 'their own corner', 'the same area as normal points')}.", SEC)

# %% [markdown]
# **Zero receiver balances.** Two receiver columns can both be 0: "receiver had nothing and still shows nothing after getting paid". Next figure checks how fraud splits over the four before/after zero patterns.

# %%
sc["dest_pattern"] = np.where(sc.old_dest == 0, "old=0", "old>0") + " / " + np.where(sc.new_dest == 0, "new=0", "new>0")
pt = sc.groupby(["type", "dest_pattern"]).agg(rows=("is_fraud", "size"), fraud=("is_fraud", "sum")); pt["rate"] = pt.fraud / pt.rows
fig, ax = plt.subplots(figsize=(10, 4)); pu = pt.rate.unstack(0) * 100; pu.plot.bar(ax=ax, rot=0, color=[BLUE, "#f58518"]); ax.set_ylabel("fraud % of rows in the cell"); ax.set_yscale("symlog", linthresh=.1); ax.set_xlabel("receiver balance before / after"); ax.set_title("Fraud rate by receiver balance pattern")
best = pt[pt.rows >= 30].rate.idxmax() if (pt.rows >= 30).any() else pt.rate.idxmax(); both0 = sc[sc.dest_zero_both == 1]
rep.fig(fig, "dest_zero_patterns", f"Highest fraud rate is {pt.loc[best, 'rate']*100:.1f}% for {best[0]} rows with receiver {best[1]} ({n_(pt.loc[best, 'rows'])} rows). The 'receiver stays at 0' pattern holds {n_(len(both0))} rows, of which {pct(both0.is_fraud.mean())} are fraud, against {pct(sc[sc.dest_zero_both == 0].is_fraud.mean(), 2)} for the rest.", SEC)

# %% [markdown]
# ## H5 and H6. Time of day
# **Why:** fraud teams staff by hour. If the fraud share peaks at night, alert volume and analyst cost change across the day.

# %%
hr = sc.groupby("hour").agg(rows=("is_fraud", "size"), fraud=("is_fraud", "sum")); hr["rate"] = hr.fraud / hr.rows
ci = np.array([wilson(k, n) for k, n in zip(hr.fraud, hr.rows)])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9)); ax[0].errorbar(hr.index, hr.rate * 100, yerr=[(hr.rate - ci[:, 0]) * 100, (ci[:, 1] - hr.rate) * 100], fmt="o-", color=RED, capsize=2); ax[0].set_xlabel("hour of day"); ax[0].set_ylabel("fraud % of rows"); ax[0].set_title("Fraud share by hour of day (95% range)")
ax[1].bar(hr.index, hr.rows, color=BLUE, alpha=.7); ax2 = ax[1].twinx(); ax2.plot(hr.index, hr.fraud, color=RED, marker="o"); ax2.grid(False); ax[1].set_title("Rows (bars) and fraud rows (line) by hour"); ax[1].set_xlabel("hour of day")
night = hr.loc[[h for h in hr.index if h < 6]]; day = hr.loc[[h for h in hr.index if 8 <= h < 20]]
r_night, r_day = night.fraud.sum() / night.rows.sum(), day.fraud.sum() / day.rows.sum()
log("H5", "fraud share higher at night", f"hours 0-5 fraud rate {pct(r_night, 2)} against hours 8-19 {pct(r_day, 2)} ({ratio(r_night, r_day):.1f}x)", r_night > 1.5 * r_day)
rep.fig(fig, "fraud_rate_by_hour", f"Fraud share is {pct(r_night, 2)} in hours 0-5 and {pct(r_day, 2)} in hours 8-19, a ratio of {ratio(r_night, r_day):.1f}. The peak hour is {hr.rate.idxmax()} ({pct(hr.rate.max(), 2)}) and the lowest is {hr.rate.idxmin()} ({pct(hr.rate.min(), 2)}).", SEC)
rep.result("fraud rate night 0-5 %", round(100 * r_night, 3)); rep.result("fraud rate day 8-19 %", round(100 * r_day, 3))

# %%
ps = sc.groupby("step").agg(rows=("is_fraud", "size"), fraud=("is_fraud", "sum")); rho_rows = ps.rows.corr(ps.fraud, method="spearman")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9)); ax[0].scatter(ps.rows, ps.fraud, s=8, alpha=.5, color=BLUE); ax[0].set_xlabel("in-scope transactions in the hour"); ax[0].set_ylabel("fraud rows in the hour"); ax[0].set_title("Does fraud follow traffic? (one dot = one hour)")
ax[1].plot(ps.index, ps.fraud.rolling(24, min_periods=1).mean(), color=RED, label="fraud rows (24 hour average)"); ax[1].set_ylabel("fraud rows"); ax[1].set_xlabel("step"); ax3 = ax[1].twinx(); ax3.plot(ps.index, ps.rows.rolling(24, min_periods=1).mean(), color=BLUE, label="traffic"); ax3.grid(False); ax[1].set_title("Daily smoothed fraud vs traffic")
cv_rows, cv_fraud = ps.rows.std() / ps.rows.mean(), ps.fraud.std() / ps.fraud.mean()
log("H6", "fraud counts flat while traffic swings", f"rank correlation of hourly traffic and hourly fraud {rho_rows:.2f}; relative spread traffic {cv_rows:.2f} vs fraud {cv_fraud:.2f}", abs(rho_rows) < .4)
rep.fig(fig, "fraud_vs_traffic_per_hour", f"Hourly traffic and hourly fraud have rank correlation {rho_rows:.2f}. Traffic varies by {cv_rows:.2f} of its mean, fraud by {cv_fraud:.2f}. " + pick(abs(rho_rows) < .4, "Fraud is injected on its own schedule and does not scale with traffic.", "Fraud rises and falls with traffic."), SEC)

# %% [markdown]
# ## H7. Amounts, and the 10 million spike
# **Why:** a hard cap shows where a simulator draws its largest values. Fraud near the cap would be easy to learn and unlikely to carry over to real data.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9)); b = np.linspace(0, 8, 65)
ax[0].hist(np.log10(norm.amount.clip(lower=1)), bins=b, density=True, alpha=.65, color=BLUE, label="normal"); ax[0].hist(np.log10(fraud.amount.clip(lower=1)), bins=b, density=True, alpha=.65, color=RED, label="fraud"); ax[0].legend(); ax[0].set_xlabel("log10 amount"); ax[0].set_title("Amount: normal vs fraud")
top = fraud.amount.nlargest(max(5, int(len(fraud) * .05))); ax[1].hist(top, bins=40, color=RED); ax[1].set_title("Largest 5% of fraud amounts"); ax[1].set_xlabel("amount")
cap_val = fraud.amount.max(); n_cap = int((fraud.amount >= cap_val * .999).sum())
log("H7", "fraud amounts larger, spike at the cap", f"median fraud {money(fraud.amount.median())} vs normal {money(norm.amount.median())}; {n_cap} fraud rows within 0.1% of the maximum {money(cap_val)}", fraud.amount.median() > norm.amount.median() and n_cap >= 5)
rep.fig(fig, "amount_fraud_vs_normal", f"Median fraud amount is {money(fraud.amount.median())} against {money(norm.amount.median())} for normal rows ({fraud.amount.median()/norm.amount.median():.1f}x). {n_cap} fraud rows sit within 0.1% of the largest value {money(cap_val)}" + pick(n_cap >= 5, ", a pile-up that looks like a cap in the simulator.", ", so no clear cap spike."), SEC)

# %%
fig, ax = plt.subplots(figsize=(9, 3.9)); bins = pd.cut(sc.amount, [0, 1e3, 1e4, 1e5, 2e5, 5e5, 1e6, 5e6, 1e9], labels=["<1k", "1-10k", "10-100k", "100-200k", "200-500k", "0.5-1M", "1-5M", ">5M"])
g = sc.groupby(bins).is_fraud.agg(["sum", "size"]); g["rate"] = g["sum"] / g["size"]; ax.bar(g.index.astype(str), g.rate * 100, color=RED); ax.set_ylabel("fraud % of rows"); ax.set_xlabel("amount band"); ax.set_title("Fraud rate by amount band")
for i, (r_, s_) in enumerate(zip(g.rate, g["size"])): ax.text(i, r_ * 100, f"n={s_:,}", ha="center", va="bottom", fontsize=7)
rep.fig(fig, "fraud_rate_by_amount_band", f"Fraud share is {pct(g.rate.iloc[0], 2)} in the smallest band and peaks at {pct(g.rate.max(), 1)} in the {g.rate.idxmax()} band. " + pick((g.rate.iloc[2:] > 0).all(), "Every band from 10-100k upward contains fraud.", "Some larger bands contain no fraud."), SEC)

# %% [markdown]
# ## H8 and H9. The receiver side: mule accounts
# **Why:** fraud money has to land somewhere. If the same receiving accounts show up again and again, a network view (who pays whom) helps. I only use **past** activity: for each row, what the receiver did in earlier hours (never the same hour). Fraud labels are used only 24 hours after they happen, because a bank learns about fraud with a delay.

# %%
rep.result("label delay hours", D.LABEL_LAG)
cust = sc[~sc.dest_merchant]; f_c, n_c = cust[cust.is_fraud == 1], cust[cust.is_fraud == 0]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9)); bins = [-.5, .5, 1.5, 3.5, 7.5, 1e9]; lab = ["0", "1", "2-3", "4-7", "8+"]
for d, col, nm in [(n_c, BLUE, "normal"), (f_c, RED, "fraud")]: ax[0].bar(np.arange(5) + (.2 if nm == "fraud" else -.2), pd.cut(d.dest_n_past, bins, labels=lab).value_counts(normalize=True).reindex(lab).values, .4, color=col, label=nm)
ax[0].set_xticks(range(5), lab); ax[0].set_xlabel("earlier transactions of the receiver"); ax[0].set_ylabel("share of rows"); ax[0].legend(); ax[0].set_title("Receiver history before this row")
ax[1].boxplot([np.log10(1 + n_c.dest_amt_past), np.log10(1 + f_c.dest_amt_past)], showfliers=False); ax[1].set_xticklabels(["normal", "fraud"]); ax[1].set_ylabel("log10(1 + money received before)"); ax[1].set_title("Receiver money history")
new_n, new_f = (n_c.dest_n_past == 0).mean(), (f_c.dest_n_past == 0).mean()
log("H8", "fraud receivers have more past activity", f"receiver never seen before: fraud {pct(new_f)} vs normal {pct(new_n)}; median history count fraud {f_c.dest_n_past.median():.0f} vs normal {n_c.dest_n_past.median():.0f}", f_c.dest_n_past.median() > n_c.dest_n_past.median())
rep.fig(fig, "receiver_history", f"A receiver with no earlier activity appears in {pct(new_f)} of fraud rows and {pct(new_n)} of normal rows. Median earlier-transaction count is {f_c.dest_n_past.median():.0f} for fraud and {n_c.dest_n_past.median():.0f} for normal. " + pick(f_c.dest_n_past.median() > n_c.dest_n_past.median(), "Fraud money lands on busier accounts.", "Fraud money does not land on busier accounts; fraud receivers are mostly fresh."), SEC)

# %%
per_dest = fraud.groupby("dest_id").size().sort_values(ascending=False); cum = per_dest.cumsum() / per_dest.sum()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9)); ax[0].plot(np.arange(1, len(cum) + 1) / len(cum), cum.values, color=RED); ax[0].plot([0, 1], [0, 1], color=GREY, ls="--"); ax[0].set_xlabel("share of fraud receiver accounts (busiest first)"); ax[0].set_ylabel("share of fraud rows"); ax[0].set_title("How concentrated is the fraud on receivers?")
vc = per_dest.value_counts().sort_index(); vc = vc[vc.index <= 10]; ax[1].bar(vc.index.astype(str), vc.values, color=RED); ax[1].set_yscale("log"); ax[1].set_xlabel("fraud rows landing on one receiver"); ax[1].set_ylabel("receiver accounts"); ax[1].set_title("Fraud rows per receiver")
reused = (per_dest > 1).mean(); top10 = per_dest.head(10).sum() / per_dest.sum()
rep.fig(fig, "mule_concentration", f"{n_(len(per_dest))} receivers took the {n_(per_dest.sum())} fraud rows. {pct(reused)} of them took more than one, the busiest took {n_(per_dest.max())}, and the top 10 receivers hold {pct(top10)} of all fraud. " + pick(reused > .1, "There is a reuse pattern a network view can use.", "Receivers are nearly one-time, so a mule network is weak here."), SEC)
rep.result("fraud receivers reused %", round(100 * reused, 2))

# %%
lag = sc.assign(b=pd.cut(sc.dest_fraud_past, [-.5, .5, 1.5, 1e9], labels=["0 earlier", "1", "2+"])).groupby("b").agg(rows=("is_fraud", "size"), fraud=("is_fraud", "sum")); lag["rate"] = lag.fraud / lag.rows
fig, ax = plt.subplots(figsize=(7, 3.9)); ax.bar(lag.index.astype(str), lag.rate * 100, color=RED); ax.set_xlabel(f"confirmed frauds on the receiver at least {D.LABEL_LAG} hours earlier"); ax.set_ylabel("fraud % of rows")
for i, (r_, n) in enumerate(zip(lag.rate, lag.rows)): ax.text(i, r_ * 100, f"n={n:,}", ha="center", va="bottom", fontsize=8)
ax.set_title("Lift from the receiver's earlier confirmed frauds")
base, lift = lag.rate.iloc[0], lag.rate.iloc[1:].max()
log("H9", "a past fraud on the receiver lifts risk", f"fraud rate {pct(base, 2)} with no earlier fraud vs {pct(lift, 2)} with some ({ratio(lift, base):.1f}x), based on {n_(lag.rows.iloc[1:].sum())} rows", lift > 3 * base and lag.rows.iloc[1:].sum() >= 20)
rep.fig(fig, "past_fraud_lift", f"Rows whose receiver had no confirmed fraud {D.LABEL_LAG}+ hours earlier have fraud rate {pct(base, 2)}; rows whose receiver did have one have {pct(lift, 2)}" + (f" ({ratio(lift, base):.1f}x). " if lift > base else ", which is lower, so an earlier fraud on the receiver does not raise risk here. ") + f"Only {n_(lag.rows.iloc[1:].sum())} rows are in those groups.", SEC)

# %% [markdown]
# ## H10. The leak hunt
# **Why:** a column "leaks" when it knows the answer because of how the data was made (or because it is only known after the event). I score every candidate column **on its own**: the chance (AUC, weighted so the sample matches real traffic) that a fraud row gets a higher value than a normal row. 0.5 is a coin flip, 1.0 is perfect. Two cases to look at: a column that scores near 1.0 alone, and a model that uses those columns and looks perfect without being usable. In a real system, `new_orig` and `new_dest` are written **after** the transaction clears, so they would not exist at decision time.

# %%
s = add_model_cols(D.load_sample()); cols = feats(["plain", "balances", "consistency", "network"])
auc = pd.Series({c: roc_auc_score(s.is_fraud, s[c], sample_weight=s.w) for c in cols}); auc1 = auc.where(auc >= .5, 1 - auc).sort_values()
known_after = {"new_orig", "new_dest", "err_orig", "err_dest", "emptied", "dest_zero_new", "dest_zero_both"}
fig, ax = plt.subplots(figsize=(9, 6.2)); ax.barh(auc1.index, auc1.values, color=[RED if c in known_after else BLUE for c in auc1.index]); ax.axvline(.5, color="k", lw=.7); ax.axvline(.9, color=GREY, ls="--"); ax.set_xlim(.45, 1.0); ax.set_xlabel("AUC of the column alone (direction ignored)")
ax.set_title("Leak hunt: one column at a time (red = only known after the transaction clears)")
sus = list(auc1.index[auc1 >= .9]); sus_known = [c for c in sus if c in known_after]
log("H10", "some single column nearly separates fraud", f"{len(sus)} columns reach 0.9 alone: {', '.join(sus) or 'none'}; of these, {len(sus_known)} are only known after the transaction", len(sus) > 0)
rep.fig(fig, "leak_hunt_single_column_auc", f"{len(sus)} columns score 0.90 or more on their own ({', '.join(sus) or 'none'}), and the best single column is {auc1.index[-1]} at {auc1.iloc[-1]:.3f}. " + pick(len(sus_known) > 0, f"{len(sus_known)} of them are written after the transaction clears, so a model leaning on them would be answering with information that a live system does not have. Notebook 02 scores models with and without them.", "None of them is a post-event column."), SEC)
rep.result("leak suspects (single AUC>=0.9)", ", ".join(sus) or "none")

# %%
cm = s[cols + ["is_fraud"]].corr(method="spearman"); keep = cm.is_fraud.abs().sort_values(ascending=False).index[1:13]; cc = cm.loc[keep, keep]
fig, ax = plt.subplots(figsize=(8, 6.6)); im = ax.imshow(cc.values, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks(range(len(keep)), keep, rotation=70, ha="right"); ax.set_yticks(range(len(keep)), keep); ax.grid(False); fig.colorbar(im)
ax.set_title("Rank correlation among the 12 columns closest to the fraud label")
hi = [(a, b, cc.loc[a, b]) for i, a in enumerate(keep) for b in keep[i + 1:] if abs(cc.loc[a, b]) > .9]
rep.fig(fig, "feature_correlation", f"The label correlates most with {keep[0]} ({cm.is_fraud[keep[0]]:+.2f}). {len(hi)} pairs among these 12 columns are above 0.9 in absolute value" + pick(len(hi) > 0, f", for example {hi[0][0]} with {hi[0][1]} ({hi[0][2]:+.2f}); these carry the same information, so importance splits between them.", "."), SEC)

# %%
sv = pd.DataFrame(V, columns=["id", "guess", "evidence", "verdict"]); print(sv.to_string(index=False))
fig, ax = plt.subplots(figsize=(11, .55 * len(sv) + .8)); ax.axis("off")
t = ax.table(cellText=sv[["id", "guess", "verdict"]].values, colLabels=["", "guess", "verdict"], loc="center", cellLoc="left", colWidths=[.06, .72, .16]); t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.5)
for i, v in enumerate(sv.verdict): t[i + 1, 2].set_facecolor("#cfe8cf" if v == "confirmed" else "#f4cccc")
rej = list(sv.id[sv.verdict == "rejected"])
rep.fig(fig, "hypothesis_scorecard", f"{int((sv.verdict == 'confirmed').sum())} of {len(sv)} guesses were confirmed by the numbers and {len(rej)} were rejected" + (f" ({', '.join(rej)})." if rej else ".") + " Each line is computed in this notebook, see the printed evidence.", SEC)
for r in V: rep.result(f"{r[0]} verdict", f"{r[3]}: {r[2]}")
print("figures so far:", rep.count())
