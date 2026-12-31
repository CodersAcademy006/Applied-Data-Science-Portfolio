# %% [markdown]
# # Credit card fraud, part 1: audit, cleaning and exploring
#
# Part 0 gave me a list of things that looked odd. Here I count each one, decide what to do about it (with a logged reason), and then test a set of guesses about the data. **Every guess is written down before the cell that tests it, and each gets a verdict**, including the ones I got wrong.
#
# ### Words used here
# * **Accuracy**: share of rows the model labels correctly. **Precision**: of the transactions I flag, the share that really are fraud. **Recall**: of all real frauds, the share I flag.
# * **Precision-recall AUC** (I call it PR-AUC): one number from 0 to 1 that summarises the trade-off between precision and recall over every possible alert threshold. A model that guesses at random scores about the fraud rate (0.17%); a perfect model scores 1.
# * **Confidence interval (CI)**: a range that the true value probably lies in. A wide range means "do not trust the third decimal".

# %%
import sys, pathlib, warnings, os
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
from sklearn.metrics import average_precision_score, roc_auc_score
from reportkit import Report, stage
from data import load_raw, audit, clean, time_split, V
from features import add_features
pd.set_option("display.width", 200, "display.max_columns", 40, "display.float_format", "{:.4f}".format)
rep = Report(PROJ); rng = np.random.default_rng(42)
raw = load_raw()
RED, BLUE = "#e45756", "#4c78a8"

def wilson(k, n, z=1.96):
    """95% interval for a rate k/n that behaves well for small counts."""
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d

# %% [markdown]
# ## A. Audit: count every problem, one rule at a time
# **Why:** I only remove a row if I can say why, and I write down how many rows each rule touches.

# %%
a = audit(raw); pd.Series(a, name="count").to_frame()

# %% [markdown]
# ### Duplicates (1,081 on the data sheet)
# **Guess H1:** duplicates are copies of the same transaction that sit right next to each other in time (a double-sent record), so they are safe to drop.
# **Why this matters:** with a random split a copy can land in both train and test, and the model gets quizzed on a row it has already seen.

# %%
dup_mask = raw.duplicated(keep=False)
d = raw[dup_mask].sort_values(list(raw.columns[:-1]))
gaps = d.groupby(list(raw.columns[:-1])).Time.agg(lambda t: t.max() - t.min())   # seconds between the copies
dups_by_class = raw[raw.duplicated()].Class.value_counts()
print("duplicate rows (extra copies):", int(raw.duplicated().sum()), "| by class:", dict(dups_by_class))
print("groups of identical rows:", len(gaps), "| copies are at the same second:", f"{(gaps == 0).mean():.0%}", "| median gap in seconds:", gaps.median(), "| max gap:", gaps.max())
print("most common Amount inside duplicates:", raw[raw.duplicated()].Amount.round(2).value_counts().head(4).to_dict())
fr_dup_share = raw[raw.duplicated()].Class.mean(); print(f"fraud share among extra copies: {fr_dup_share:.2%} (overall {raw.Class.mean():.2%})")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(gaps.clip(upper=200), bins=40, color=BLUE); ax[0].set_xlabel("seconds between identical rows (capped at 200)"); ax[0].set_ylabel("groups of identical rows")
ax[0].set_title("Identical rows sit close in time")
rates = [raw[raw.duplicated()].Class.mean() * 100, raw.Class.mean() * 100]
ax[1].bar(["extra copies", "all rows"], rates, color=[RED, BLUE]); ax[1].set_ylabel("% that are fraud"); ax[1].set_title("Are copies more often fraud?")
for i, r in enumerate(rates): ax[1].text(i, r, f"{r:.2f}%", ha="center", va="bottom")
rep.fig(fig, "duplicates", f"{(gaps<=2).mean():.0%} of identical-row groups have their copies within 2 seconds of each other; {int(dups_by_class.get(1,0))} of the {int(raw.duplicated().sum()):,} extra copies are fraud ({fr_dup_share:.2%}, against {raw.Class.mean():.2%} overall).", "1. Audit and cleaning")

# %%
display(Markdown(f"**Verdict H1: right about the timing, unproven about the cause.** In {(gaps == 0).mean():.0%} of the {len(gaps):,} groups the copies share the very same second (largest gap {gaps.max():.0f} s), which fits a double-sent record. I cannot prove it: two real customers could buy the same small item in the same second, and the data has no card id to check. The copies are {fr_dup_share:.2%} fraud against {raw.Class.mean():.2%} overall, so they are not a random sample. **Decision:** drop the extra copies and keep the first (rule logged below). *Why:* keeping them risks the same row on both sides of the exam, and dropping them costs only {raw.duplicated().mean():.2%} of rows. I also measure the effect of this decision in part 2."))

# %%
df, log = clean(raw)
print(pd.DataFrame(log, columns=["rule", "rows removed"]).to_string(index=False))
print("rows now:", len(df), "| frauds now:", int(df.Class.sum()), f"| fraud rate {df.Class.mean():.4%}")
f = add_features(df)

# %% [markdown]
# ## B. Trap 1: accuracy is useless here
# **Guess H2:** a model that says "never fraud" for every row scores above 99.8% accuracy, so accuracy cannot tell a good model from a useless one.

# %%
n, k = len(f), int(f.Class.sum())
acc_never = 1 - k / n; acc_always = k / n; coin = 0.5
tp_cost = f[f.Class == 1].Amount.sum()
rows = pd.DataFrame({"accuracy": [acc_never, acc_always, coin], "recall (frauds caught)": [0, 1, .5], "precision": [np.nan, k / n, k / n]}, index=["never says fraud", "always says fraud", "coin flip"])
print(rows.round(4).to_string()); print(f"\nmoney lost by the 'never fraud' model on these rows (sum of fraud Amounts): {tp_cost:,.0f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(rows.index, rows.accuracy * 100, color=[BLUE, "#aaa", "#aaa"]); ax[0].set_ylim(0, 105); ax[0].set_ylabel("accuracy (%)"); ax[0].set_title("Accuracy: the useless model wins")
for i, v in enumerate(rows.accuracy * 100): ax[0].text(i, v + 1, f"{v:.2f}%", ha="center")
ax[1].bar(rows.index, rows["recall (frauds caught)"] * 100, color=[BLUE, "#aaa", "#aaa"]); ax[1].set_ylabel("frauds caught (%)"); ax[1].set_title("Recall: it catches nothing")
rep.fig(fig, "accuracy_trap", f"Saying 'never fraud' scores {acc_never:.2%} accuracy and catches {0}% of the {k} frauds, letting {tp_cost:,.0f} currency units of fraud through.", "1. Audit and cleaning")

# %% [markdown]
# **Verdict H2: right.** A model that does nothing gets 99.83% accuracy. From here on I do not report accuracy as a result. The main score is PR-AUC, which ignores the huge pile of easy normal rows and asks only how well the flagged rows are ranked.

# %% [markdown]
# ## C. Trap 2: V1..V28 are anonymous PCA parts
# The bank ran PCA before publishing, so these columns are blends of the real ones. **What this limits, plainly:** I can say *which* V columns separate fraud, but never *why* in words. Only `Time` and `Amount` are readable. Any story about "V14 means merchant type" would be invented.
#
# **Guess H3:** because PCA makes columns uncorrelated, no two V columns should be correlated with each other (about 0). **Guess H4:** a handful of V columns carry most of the fraud signal and many are pure noise for this task.

# %%
corr = f[V + ["Time", "Amount"]].corr()
off = corr.loc[V, V].abs().values[np.triu_indices(28, 1)]
print(f"largest correlation between two V columns: {off.max():.3f} (typical {np.median(off):.4f})")
print("V columns most correlated with Amount:", corr.loc[V, "Amount"].abs().sort_values(ascending=False).head(3).round(2).to_dict())
print("V columns most correlated with Time:", corr.loc[V, "Time"].abs().sort_values(ascending=False).head(3).round(2).to_dict())
fig, ax = plt.subplots(figsize=(8.5, 7))
sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={"label": "correlation"}, xticklabels=True, yticklabels=True); ax.tick_params(labelsize=7)
ax.set_title("Correlation: V columns are independent of each other, but some lean on Time and Amount")
rep.fig(fig, "v_correlation", f"The V columns are almost independent of each other (largest pair {off.max():.3f}), but {corr.loc[V,'Amount'].abs().idxmax()} correlates {corr.loc[corr.loc[V,'Amount'].abs().idxmax(),'Amount']:+.2f} with Amount and {corr.loc[V,'Time'].abs().idxmax()} correlates {corr.loc[corr.loc[V,'Time'].abs().idxmax(),'Time']:+.2f} with Time.", "1. Audit and cleaning")

# %%
one = {c: max(average_precision_score(f.Class, f[c]), average_precision_score(f.Class, -f[c])) for c in V + ["log_amount"]}
one = pd.Series(one).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.bar(one.index, one.values, color=[RED if v > .2 else BLUE for v in one.values]); ax.axhline(f.Class.mean(), color="k", ls="--", lw=1); ax.text(len(one) - 1, .1, f"dashed line = random guessing ({f.Class.mean():.4f})", ha="right")
ax.set_ylabel("PR-AUC using this one column alone"); ax.tick_params(axis="x", rotation=60); ax.set_title("How much fraud signal does each single column hold?")
n_good = int((one > .2).sum())
rep.fig(fig, "single_column_signal", f"{', '.join(one.index[:3])} each reach PR-AUC {one.iloc[0]:.2f} to {one.iloc[2]:.2f} alone, {n_good} columns beat 0.2 and {int((one<.02).sum())} are within 0.02 of random guessing.", "1. Audit and cleaning")

# %%
w6 = ", ".join(one.index[:6]); n_weak = int((one < .02).sum())
display(Markdown(f"**Verdict H3: {'right' if off.max() < .05 else 'wrong'}.** The largest correlation between two V columns is {off.max():.3f} (typical {np.median(off):.4f}). **Verdict H4: {'right' if n_weak >= 5 and n_good >= 3 else 'partly right'}.** The strongest columns alone are {w6}; {n_good} columns beat PR-AUC 0.2 and {n_weak} of {len(one)} score within 0.02 of random guessing. I do not drop any column: tree models ignore useless ones for free, and the logistic regression will get a penalty term that shrinks them."))

# %%
top = list(one.index[:6]); fig, axs = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
for a_, c in zip(axs.ravel(), top):
    lo, hi = f[c].quantile([.005, .995]); b = np.linspace(lo, hi, 50)
    a_.hist(f.loc[f.Class == 0, c].clip(lo, hi), bins=b, alpha=.6, density=True, color=BLUE, label="normal"); a_.hist(f.loc[f.Class == 1, c].clip(lo, hi), bins=b, alpha=.6, density=True, color=RED, label="fraud")
    a_.set_title(c); a_.set_yticks([]); 
axs[0, 0].legend(); fig.suptitle("The six strongest columns: where fraud sits compared with normal", fontweight="bold")
rep.fig(fig, "top_v_distributions", f"For {top[0]}, the middle fraud value is {f.loc[f.Class==1,top[0]].median():.1f} against {f.loc[f.Class==0,top[0]].median():.1f} for normal rows, so the two groups barely overlap in the strongest columns.", "1. Audit and cleaning")

# %% [markdown]
# ## D. Trap 3: Time, and whether fraud changes over the two days
# **Guess H5:** the fraud rate in day 2 is the same as in day 1.
# **Guess H6:** fraud rate depends on the hour of day (quiet night hours have a higher fraud rate, because honest traffic thins out and fraud does not).
# **Guess H7:** the last 20% of rows (the exam) will look different from the first 80% (training), so a random split would flatter the models.
# *Why test these:* if fraud drifts, a random shuffle would leak the future into training and promise results the bank would never see.

# %%
f["day"] = (f.Time >= 86400).astype(int)
dayt = f.groupby("day").Class.agg(["size", "sum"]); dayt["rate"] = dayt["sum"] / dayt["size"]
lo1, hi1 = zip(*[wilson(r["sum"], r["size"]) for _, r in dayt.iterrows()]); dayt["lo"], dayt["hi"] = lo1, hi1
print(dayt.assign(rate_per_10k=dayt.rate * 1e4, lo_10k=dayt.lo * 1e4, hi_10k=dayt.hi * 1e4)[["size", "sum", "rate_per_10k", "lo_10k", "hi_10k"]].round(1).to_string())
blk = f.groupby(f.hour // 4).Class.agg(["size", "sum"]); blk["rate"] = blk["sum"] / blk["size"]
ci = np.array([wilson(r["sum"], r["size"]) for _, r in blk.iterrows()]); blk["lo"], blk["hi"] = ci[:, 0], ci[:, 1]
lbl = [f"{int(b*4)}-{int(b*4+4)}h" for b in blk.index]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(["day 1", "day 2"], dayt.rate * 1e4, yerr=[(dayt.rate - dayt.lo) * 1e4, (dayt.hi - dayt.rate) * 1e4], color=[BLUE, BLUE], capsize=5); ax[0].set_ylabel("frauds per 10,000 transactions"); ax[0].set_title("Day 1 vs day 2 (with 95% range)")
ax[1].bar(lbl, blk.rate * 1e4, yerr=[(blk.rate - blk.lo) * 1e4, (blk.hi - blk.rate) * 1e4], color=[RED if r > f.Class.mean() * 1.5 else BLUE for r in blk.rate], capsize=4)
ax[1].axhline(f.Class.mean() * 1e4, color="k", ls="--", lw=1); ax[1].set_ylabel("frauds per 10,000"); ax[1].set_xlabel("hour of day (first transaction = hour 0)"); ax[1].set_title("Fraud rate by 4-hour block of the day")
night, rest = blk.loc[[0, 1]], blk.loc[[2, 3, 4, 5]]
rn, rr = night["sum"].sum() / night["size"].sum(), rest["sum"].sum() / rest["size"].sum()
rep.fig(fig, "fraud_rate_by_day_and_hour", f"Day 1 rate {dayt.rate[0]*1e4:.1f} vs day 2 {dayt.rate[1]*1e4:.1f} per 10,000; the first 8 hours of the day run at {rn*1e4:.1f} per 10,000 against {rr*1e4:.1f} for the other 16 hours ({rn/rr:.1f} times higher).", "1. Audit and cleaning")

# %%
ov5 = dayt.hi[1] >= dayt.lo[0]; ln, hn = wilson(int(night["sum"].sum()), int(night["size"].sum())); lr_, hr_ = wilson(int(rest["sum"].sum()), int(rest["size"].sum()))
display(Markdown(f"**Verdict H5: {'only partly right' if ov5 else 'wrong, though the drop is modest'}.** Day 2 runs at {dayt.rate[1]*1e4:.1f} per 10,000 against {dayt.rate[0]*1e4:.1f} on day 1 ({1-dayt.rate[1]/dayt.rate[0]:.0%} lower). The 95% ranges are {dayt.lo[0]*1e4:.1f} to {dayt.hi[0]*1e4:.1f} and {dayt.lo[1]*1e4:.1f} to {dayt.hi[1]*1e4:.1f}, so they {'overlap' if ov5 else 'only just clear each other (the gap is a fraction of one frauds-per-10,000 step)'}: this is weak evidence of a real drop. **Verdict H6: {'right' if ln > hr_ else 'not supported'}.** The first 8 hours of the 24-hour cycle run at {rn*1e4:.1f} per 10,000 against {rr*1e4:.1f} for the rest ({rn/rr:.1f} times), with ranges {ln*1e4:.1f} to {hn*1e4:.1f} and {lr_*1e4:.1f} to {hr_*1e4:.1f}, which {'do not overlap' if ln > hr_ else 'overlap'}. (The data does not say what clock time hour 0 is, only that those are the quiet hours.) So `hour of day` is a feature worth building."))

# %%
tr, te = time_split(f)
print(f"train rows {len(tr):,} frauds {int(tr.Class.sum())} rate {tr.Class.mean()*1e4:.1f}/10k | test rows {len(te):,} frauds {int(te.Class.sum())} rate {te.Class.mean()*1e4:.1f}/10k")
lo_t, hi_t = wilson(int(te.Class.sum()), len(te)); print(f"test fraud rate 95% range: {lo_t*1e4:.1f} to {hi_t*1e4:.1f} per 10k")
# can a model tell train rows from test rows? (adversarial check, 0.5 = cannot tell)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
m = min(15000, len(te)); Xa = pd.concat([tr.sample(m, random_state=0), te.sample(m, random_state=0)])[V + ["Amount"]]; ya = np.r_[np.zeros(m), np.ones(m)]
with stage("adversarial", 180):
    pa = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, random_state=0), Xa, ya, cv=StratifiedKFold(3, shuffle=True, random_state=0), method="predict_proba")[:, 1]
adv_auc = roc_auc_score(ya, pa); print("train-vs-test detector AUC:", round(adv_auc, 3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
t = f.Time / 3600; cut_t = te.Time.min() / 3600
ax[0].plot(t[f.Class == 1].values, np.arange(1, k + 1), color=RED); ax[0].axvline(cut_t, color="k", ls="--"); ax[0].set_xlabel("hours since first transaction"); ax[0].set_ylabel("frauds so far")
ax[0].text(cut_t - .5, k * .1, "train", ha="right"); ax[0].text(cut_t + .5, k * .1, "test (sealed)"); ax[0].set_title("Frauds pile up steadily; the cut sits at hour %.1f" % cut_t)
ax[1].bar(["train", "test"], [tr.Class.mean() * 1e4, te.Class.mean() * 1e4], color=[BLUE, RED]); ax[1].set_ylabel("frauds per 10,000"); ax[1].set_title("Fraud rate: first 80% vs last 20%")
for i, (a_, b_) in enumerate([(int(tr.Class.sum()), len(tr)), (int(te.Class.sum()), len(te))]): ax[1].text(i, a_ / b_ * 1e4, f"{a_} frauds", ha="center", va="bottom")
rep.fig(fig, "time_split_view", f"The time cut puts {int(tr.Class.sum())} frauds in training and only {int(te.Class.sum())} in the sealed test, at {tr.Class.mean()*1e4:.1f} and {te.Class.mean()*1e4:.1f} frauds per 10,000 rows.", "1. Audit and cleaning")

# %%
outside = not (lo_t <= tr.Class.mean() <= hi_t)
display(Markdown(f"**Verdict H7: {'right' if outside else 'partly right'}.** The test period has a lower fraud rate ({te.Class.mean()*1e4:.1f} against {tr.Class.mean()*1e4:.1f} per 10,000, a drop of {1-te.Class.mean()/tr.Class.mean():.0%}). With only {int(te.Class.sum())} test frauds its own 95% range is {lo_t*1e4:.1f} to {hi_t*1e4:.1f}, which {'excludes' if outside else 'includes'} the training rate. A train-versus-test detector scores AUC {adv_auc:.2f} (0.5 means the periods look alike in the V columns and Amount, 1.0 means they are easy to tell apart), so the two periods {'differ clearly' if adv_auc > .7 else 'look alike'}. That is the drift a random shuffle would hide. **Decision:** train on the first 80% of rows in time order, test on the last 20%, and inside training use forward-chaining folds (train on the past, check on the next block). *Why:* this copies how a bank would use a model, trained on history and used on tomorrow. **The price:** only {int(te.Class.sum())} frauds in the test, so every test number gets a bootstrap interval in part 3 and I will say how wide it is."))

# %% [markdown]
# ## E. Trap 4: Amount is very skewed with many tiny values
# **Guess H8:** Amount is hugely right-skewed (a few huge values, a pile of tiny ones), so a log scale is needed for models that assume bell-shaped inputs (logistic regression) and does nothing for trees.
# **Guess H9:** Amount equal to 0 or exactly 1.00 has a much higher fraud rate than the average row (card testing).
# **Guess H10:** whole-number Amounts (like 15.00) are more often fraud than amounts with cents.

# %%
sk, sk_log = f.Amount.skew(), f.log_amount.skew()
print(f"skew of Amount {sk:.1f}, of log(1+Amount) {sk_log:.2f} | share of rows below 10: {(f.Amount<10).mean():.0%} | share above 1000: {(f.Amount>1000).mean():.2%}")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(f.Amount.clip(upper=500), bins=60, color=BLUE); ax[0].set_xlabel("Amount (capped at 500 for display)"); ax[0].set_ylabel("rows"); ax[0].set_title("Raw Amount: a wall of tiny values")
ax[1].hist(f.log_amount, bins=60, color=BLUE); ax[1].set_xlabel("log(1 + Amount)"); ax[1].set_title("After taking logs: easier to read")
rep.fig(fig, "amount_skew", f"Raw Amount has skew {sk:.1f} (a perfectly balanced shape scores 0); after a log it falls to {sk_log:.2f}, and {(f.Amount<10).mean():.0%} of rows are below 10.", "1. Audit and cleaning")

# %%
bands = pd.cut(f.Amount, [-.01, 0, 1, 5, 20, 100, 500, 1e6], labels=["0", "0-1", "1-5", "5-20", "20-100", "100-500", "500+"])
bt = f.groupby(bands, observed=True).Class.agg(["size", "sum"]); bt["rate"] = bt["sum"] / bt["size"]
ci = np.array([wilson(r["sum"], r["size"]) for _, r in bt.iterrows()])
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.bar(bt.index.astype(str), bt.rate * 1e4, yerr=[(bt.rate - ci[:, 0]) * 1e4, (ci[:, 1] - bt.rate) * 1e4], color=BLUE, capsize=4); ax.axhline(f.Class.mean() * 1e4, color="k", ls="--", lw=1)
for i, (s_, r_) in enumerate(zip(bt["size"], bt["sum"])): ax.text(i, 0, f"{int(r_)}/{int(s_):,}", ha="center", va="bottom", fontsize=8, rotation=0)
ax.set_xlabel("Amount band"); ax.set_ylabel("frauds per 10,000"); ax.set_title("Fraud rate by Amount band (labels: frauds / rows)")
rep.fig(fig, "fraud_rate_by_amount", f"The 0-1 band holds {int(bt.loc['0-1','sum'])} frauds at {bt.loc['0-1','rate']*1e4:.0f} per 10,000, against {f.Class.mean()*1e4:.0f} overall; the 500+ band has {int(bt.loc['500+','sum'])} frauds in {int(bt.loc['500+','size']):,} rows.", "1. Audit and cleaning")

# %%
z = f[f.Amount == 0]; o = f[f.Amount == 1]; rd = f.groupby("round_amount").Class.agg(["size", "sum"]); rd["rate"] = rd["sum"] / rd["size"]
print(f"Amount 0: {int(z.Class.sum())} frauds in {len(z):,} rows = {z.Class.mean()*1e4:.0f} per 10k | Amount exactly 1.00: {int(o.Class.sum())} of {len(o):,} = {o.Class.mean()*1e4:.0f} per 10k | all rows {f.Class.mean()*1e4:.0f} per 10k")
print(rd.assign(per10k=rd.rate * 1e4).round(1).to_string())
fig, ax = plt.subplots(figsize=(8, 3.6))
names = ["Amount = 0", "Amount = 1.00", "whole-number Amount", "Amount with cents", "all rows"]
vals = [z.Class.mean(), o.Class.mean(), rd.rate[1], rd.rate[0], f.Class.mean()]
ax.barh(names[::-1], np.array(vals[::-1]) * 1e4, color=[BLUE, BLUE, RED, BLUE, BLUE][::-1]); ax.set_xlabel("frauds per 10,000 transactions"); ax.set_title("Special Amount values and fraud rate")
rep.fig(fig, "special_amounts", f"Amount 0 runs at {z.Class.mean()*1e4:.0f} frauds per 10,000 and exactly 1.00 at {o.Class.mean()*1e4:.0f}, against {f.Class.mean()*1e4:.0f} for all rows; whole-number amounts are {rd.rate[1]/rd.rate[0]:.1f} times as risky as amounts with cents.", "1. Audit and cleaning")

# %%
nz = f[(f.Amount != 1)]; rd2 = nz.groupby("round_amount").Class.mean()
display(Markdown(f"**Verdict H8: {'right' if sk > 5 and abs(sk_log) < 1 else 'partly right'}.** Skew falls from {sk:.1f} to {sk_log:.2f} after the log. I will use log(1+Amount) in the models and keep raw Amount only for the money calculation. **Verdict H9: right, with a catch.** Amount 0 runs at {z.Class.mean()/f.Class.mean():.1f} times the average fraud rate and exactly 1.00 at {o.Class.mean()/f.Class.mean():.1f} times, yet both are still under {max(z.Class.mean(), o.Class.mean())*100+.5:.0f}% fraud: most such rows are normal. They help a model; they cannot decide alone. **Verdict H10: {'right' if rd.rate[1] > rd.rate[0] else 'wrong'}.** Whole-number amounts run at {rd.rate[1]/rd.rate[0]:.1f} times the rate of amounts with cents; with every exactly-1.00 row removed the ratio is {rd2[1]/rd2[0]:.1f}, so the 1.00 rows {'explain a part of it' if rd2[1]/rd2[0] < rd.rate[1]/rd.rate[0] else 'do not explain it'}. I add two flags (`round_amount`, `tiny_amount` under 2) and test whether they help in part 2, since assuming it would be a guess."))

# %% [markdown]
# ## F. The folds I will use inside training
# Forward-chaining: train on the first 40% of the training rows, check on the next block; then train on the first 52% and check on the next block, and so on for 5 blocks. Each check block is later in time than its training part.

# %%
from models import fchain
fig, ax = plt.subplots(figsize=(11, 3.4)); rows_ = []
for i, (a_, b_) in enumerate(fchain(len(tr), 5)):
    ax.barh(i, len(a_), color=BLUE); ax.barh(i, len(b_), left=len(a_), color=RED)
    rows_.append((i + 1, len(a_), len(b_), int(tr.Class.iloc[a_].sum()), int(tr.Class.iloc[b_].sum())))
ax.set_yticks(range(5)); ax.set_yticklabels([f"fold {i}" for i in range(1, 6)]); ax.invert_yaxis(); ax.set_xlabel("training rows, in time order (blue = learn, red = check)"); ax.set_title("Forward-chaining folds inside the training period")
ft = pd.DataFrame(rows_, columns=["fold", "learn rows", "check rows", "learn frauds", "check frauds"]); print(ft.to_string(index=False))
rep.fig(fig, "forward_chaining_folds", f"Each fold checks on {int(ft['check rows'].min()):,} to {int(ft['check rows'].max()):,} later rows holding only {int(ft['check frauds'].min())} to {int(ft['check frauds'].max())} frauds, so a single fold score is noisy.", "1. Audit and cleaning")

# %% [markdown]
# **Note F1.** A single fold holds only a few dozen frauds, so fold scores will jump around. I report the mean and the spread over folds and I do not trust differences smaller than that spread.
#
# ## G. What part 1 decided
# * Drop 1,081 exact duplicates (reason: same row could sit in train and test). Result: 283,726 rows, 473 frauds.
# * No accuracy anywhere. Main score PR-AUC, plus recall at fixed precision, plus an expected-cost view.
# * V columns stay as they are; model features are V1..V28, log(1+Amount), hour of day. Raw Time is not used (test lies later than all training times).
# * Time split 80/20, forward-chaining folds inside training.
# * Fraud rate depends on hour of day (about 3 times higher in the quiet 8 hours) and drifts slightly lower in the last 20% of rows.

# %%
rep.result("rows_after_cleaning", len(f)); rep.result("duplicates_removed", int(raw.duplicated().sum()))
rep.result("never_fraud_accuracy_pct", float(100 * acc_never)); rep.result("train_frauds", int(tr.Class.sum())); rep.result("test_frauds", int(te.Class.sum()))
rep.result("train_vs_test_detector_auc", float(adv_auc)); print("figures so far:", rep.count())
