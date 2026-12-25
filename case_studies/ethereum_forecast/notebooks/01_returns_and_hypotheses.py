# %% [markdown]
# # Ethereum forecast, part 1: how daily returns behave, and ten written-down guesses
#
# Part 0 settled what is in the file. Here I look at how the price moves from one day to the next, because a forecast can only be as good as the patterns it can find.
#
# **How this notebook works**
# 1. Turn prices into **log returns** (explained below).
# 2. Look at their shape, memory, weekday pattern, and link to volume and range.
# 3. Ten guesses, **written before the tests ran**, each with a verdict computed from the numbers.
#
# **Words used here**
# * **Log return**: log(today's close / yesterday's close). For small moves it equals the percent change (0.02 is about +2%), and log returns add up over days.
# * **Autocorrelation (ACF)**: how strongly a series lines up with itself shifted by some lags. 0 means no link, 1 means identical.
# * **Volatility**: how big the daily moves are, measured as the standard deviation of returns.
# * **Volatility clustering**: big moves tend to arrive in bunches.
# * **Excess kurtosis**: how much heavier the tails are than a bell curve (a bell curve scores 0).
# * **Variance ratio (VR)**: the variance of k-day returns divided by k times the variance of 1-day returns. 1 means a pure random walk; above 1 means moves tend to continue; below 1 means they tend to reverse.
# * **p-value**: how surprising the data would be if there were really no effect. Below 0.05 is the usual line for "unlikely to be luck".
#
# **Scope.** Everything below uses only the **development part** (all days before the sealed final exam). The last 365 days stay unseen until part 3, so no later setting can be shaped by looking at them.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import acf, adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.gofplots import qqplot
from reportkit import Report
from data import OUT_DIR, load_daily, EXAM_DAYS
from features import make_xy
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(OUT_DIR)
d = load_daily(); X, y1, c1 = make_xy(d)
exam_first_feature_day = X.index[len(X) - EXAM_DAYS]
dev = d[d.index < exam_first_feature_day + pd.Timedelta(days=1)]     # includes the close of the day before the first exam target
r = np.log(dev.close).diff().dropna()
absr = r.abs()
nxt = r.shift(-1)
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
print(f"development days {len(dev):,} ({dev.index.min().date()} to {dev.index.max().date()}); returns {len(r):,}; sealed exam targets start after {exam_first_feature_day.date()}")
rep.result("development returns", len(r)); rep.result("daily return mean (dev)", r.mean()); rep.result("daily return std (dev)", r.std())
H = {}

# %% [markdown]
# ## Ten guesses, written before testing
# * **H1** Daily returns have no memory: a Ljung-Box test over 10 lags will not find autocorrelation (p above 0.05).
# * **H2** The size of moves clusters: the lag-1 autocorrelation of absolute returns is above 0.2.
# * **H3** The weekday changes the average return (Kruskal-Wallis p below 0.05).
# * **H4** The weekday changes the size of moves (Kruskal-Wallis on absolute returns, p below 0.05).
# * **H5** Tails are heavy: excess kurtosis above 3.
# * **H6** A big move today is followed by a reversal tomorrow: the correlation between today's and tomorrow's return is negative with p below 0.05.
# * **H7** Busy days are big-move days: the Spearman correlation between the change in log volume and the absolute return is above 0.2.
# * **H8** There are more up days than down days: the share of up days is above 50% with a binomial p below 0.05.
# * **H9** At 5 days the price still looks like a random walk: the variance ratio sits between 0.8 and 1.2.
# * **H10** The price level is non-stationary and the return series is stationary (augmented Dickey-Fuller p above 0.05 for log price and below 0.01 for returns).

# %% [markdown]
# ## 1. The return series
# **Why:** returns put 2018 and 2024 on the same footing; a 5% move means the same thing at 100 dollars and at 4,000 dollars.

# %%
fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax[0].plot(r.index, r * 100, lw=.5, color="#4c78a8"); ax[0].set_ylabel("daily return (%)")
ax[1].plot(r.index, r.rolling(30).std() * 100, lw=1, color="#e6550d"); ax[1].set_ylabel("30-day std of returns (%)")
big = r.abs().idxmax()
rep.fig(fig, "return_series", f"Daily returns have mean {r.mean()*100:.2f}% and standard deviation {r.std()*100:.2f}%. The biggest single move is {r[big]*100:+.1f}% on {big.date()}. The 30-day volatility swings from {r.rolling(30).std().min()*100:.1f}% to {r.rolling(30).std().max()*100:.1f}%.", "2. Shape of returns")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].hist(r * 100, bins=100, density=True, color="#9ecae1", label="returns")
xs = np.linspace(r.min(), r.max(), 400) * 100
ax[0].plot(xs, stats.norm.pdf(xs, r.mean() * 100, r.std() * 100), color="#e6550d", label="bell curve, same mean and std"); ax[0].set_yscale("log"); ax[0].set_ylim(1e-4, None)
ax[0].set_xlabel("daily return (%)"); ax[0].set_ylabel("density (log axis)"); ax[0].legend(fontsize=8)
qqplot(r.values, line="s", ax=ax[1], markersize=2, alpha=.5); ax[1].set_title("Normal QQ plot")
kurt = stats.kurtosis(r); sk = stats.skew(r)
H["H5"] = verdict("H5 heavy tails", kurt > 3, f"excess kurtosis is {kurt:.1f} and skew is {sk:.2f}.")
rep.fig(fig, "return_shape", f"Excess kurtosis is {kurt:.1f} (a bell curve scores 0): {(r.abs()>3*r.std()).mean()*100:.1f}% of days move more than 3 standard deviations, against 0.3% for a bell curve. Big days are the reason squared-error scores are noisy.", "2. Shape of returns")
rep.result("excess kurtosis (dev)", kurt)

# %% [markdown]
# ## 2. Memory in the returns
# **Why:** if today's return carried information about tomorrow's, a simple linear model could use it. This is the core of the forecasting question.

# %%
n_ = len(r); band = 1.96 / np.sqrt(n_)
a_r = acf(r, nlags=30, fft=True); a_abs = acf(absr, nlags=30, fft=True); a_sq = acf(r ** 2, nlags=30, fft=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
ax[0].bar(range(1, 31), a_r[1:], color="#4c78a8"); ax[0].axhspan(-band, band, color="grey", alpha=.25); ax[0].set_title("Returns"); ax[0].set_xlabel("lag (days)"); ax[0].set_ylabel("autocorrelation")
ax[1].bar(range(1, 31), a_abs[1:], color="#e6550d"); ax[1].axhspan(-band, band, color="grey", alpha=.25); ax[1].set_title("Absolute returns (size of the move)"); ax[1].set_xlabel("lag (days)")
lb = acorr_ljungbox(r, lags=[10]).iloc[0]
out_band = int((np.abs(a_r[1:]) > band).sum())
H["H1"] = verdict("H1 no memory in returns", lb.lb_pvalue > .05, f"Ljung-Box p over 10 lags is {lb.lb_pvalue:.3f}; {out_band} of 30 lags leave the grey band.")
H["H2"] = verdict("H2 clustering of move size", a_abs[1] > .2, f"lag-1 autocorrelation of absolute returns is {a_abs[1]:.2f}.")
rep.fig(fig, "acf_returns_abs", f"Returns show almost no memory (lag-1 autocorrelation {a_r[1]:+.3f}, band +-{band:.3f}, {out_band} of 30 lags outside the band). Sizes of moves do: lag-1 is {a_abs[1]:.2f} and still {a_abs[10]:.2f} at lag 10.", "3. Memory")
rep.result("ACF lag1 returns", a_r[1]); rep.result("ACF lag1 absolute returns", a_abs[1]); rep.result("Ljung-Box p (10 lags)", lb.lb_pvalue)

# %%
fig, ax = plt.subplots(figsize=(6.2, 5))
ax.hexbin(r.values[:-1] * 100, r.values[1:] * 100, gridsize=45, extent=(-15, 15, -15, 15), bins="log", cmap="Blues")
b = np.polyfit(r.values[:-1], r.values[1:], 1); xs = np.linspace(-.15, .15, 10)
ax.plot(xs * 100, (b[0] * xs + b[1]) * 100, color="#e6550d", label=f"fit: slope {b[0]:+.3f}"); ax.legend()
ax.set_xlabel("today's return (%)"); ax.set_ylabel("tomorrow's return (%)")
cc, pc = stats.pearsonr(r.values[:-1], r.values[1:])
H["H6"] = verdict("H6 reversal after a move", cc < 0 and pc < .05, f"correlation of today with tomorrow is {cc:+.3f} (p {pc:.3f}).")
rep.fig(fig, "lag1_scatter", f"Today's return against tomorrow's: a cloud with correlation {cc:+.3f} (p {pc:.3f}). The fitted slope is {b[0]:+.3f}, so a 10% move today moves the best linear guess for tomorrow by {b[0]*10:+.2f} points.", "3. Memory")
rep.result("corr(r_t, r_t+1) dev", cc)

# %%
q = pd.qcut(r.shift(1).dropna(), 10, labels=False)
nx = r.reindex(q.index)
g = nx.groupby(q).agg(["mean", "sem"]) * 100
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(range(10), g["mean"], yerr=1.96 * g["sem"], color="#9ecae1", capsize=3); ax.axhline(0, color="k", lw=.6)
ax.set_xlabel("decile of the previous day's return (0 = worst days, 9 = best days)"); ax.set_ylabel("average return next day (%)")
worst, best = g["mean"].iloc[0], g["mean"].iloc[-1]
sig_n = int(((g["mean"] - 1.96 * g["sem"] > 0) | (g["mean"] + 1.96 * g["sem"] < 0)).sum())
rep.fig(fig, "next_day_by_decile", f"After the worst tenth of days the next day averages {worst:+.2f}%, after the best tenth {best:+.2f}%. {sig_n} of 10 deciles have an interval that excludes zero, so the picture is {'a real tilt' if sig_n >= 3 else 'mostly noise around zero'}.", "3. Memory")

# %%
ks = [1, 2, 3, 5, 7, 10, 14, 21, 30]
lp = np.log(dev.close)
def vr(k):
    rk = (lp - lp.shift(k)).dropna(); return rk.var() / (k * r.var())
vrs = pd.Series({k: vr(k) for k in ks})
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(vrs.index, vrs.values, "o-", color="#4c78a8"); ax.axhline(1, color="k", lw=.7, ls="--"); ax.axhspan(.8, 1.2, color="green", alpha=.1)
ax.set_xlabel("horizon k (days)"); ax.set_ylabel("variance ratio")
H["H9"] = verdict("H9 random walk at 5 days", .8 <= vrs[5] <= 1.2, f"variance ratio at 5 days is {vrs[5]:.2f}, at 30 days {vrs[30]:.2f}.")
rep.fig(fig, "variance_ratio", f"Variance ratio is {vrs[2]:.2f} at 2 days, {vrs[5]:.2f} at 5 days and {vrs[30]:.2f} at 30 days. Values near 1 mean multi-day moves are about as wide as a random walk predicts; the shaded band is 0.8 to 1.2. Overlapping windows make this a rough guide.", "3. Memory")
rep.result("variance ratio 5d", vrs[5]); rep.result("variance ratio 30d", vrs[30])

# %% [markdown]
# ## 3. Calendar effects
# **Why:** weekday patterns are the cheapest signal a forecaster could use, and the original project's data could never show them.

# %%
wd = r.groupby(r.index.dayofweek).agg(["mean", "sem", "count"])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].bar(DOW, wd["mean"] * 100, yerr=1.96 * wd["sem"] * 100, color="#9ecae1", capsize=3); ax[0].axhline(0, color="k", lw=.6); ax[0].set_ylabel("average return (%)")
ax[1].bar(DOW, absr.groupby(absr.index.dayofweek).mean() * 100, color="#e6550d"); ax[1].set_ylabel("average size of move (%)")
kw1 = stats.kruskal(*[g_.values for _, g_ in r.groupby(r.index.dayofweek)]); kw2 = stats.kruskal(*[g_.values for _, g_ in absr.groupby(absr.index.dayofweek)])
H["H3"] = verdict("H3 weekday changes the return", kw1.pvalue < .05, f"Kruskal-Wallis p is {kw1.pvalue:.3f}.")
H["H4"] = verdict("H4 weekday changes the move size", kw2.pvalue < .05, f"Kruskal-Wallis p is {kw2.pvalue:.3f}.")
bd = wd["mean"].idxmax(); wdd = wd["mean"].idxmin()
rep.fig(fig, "weekday_effect", f"Best weekday for average return is {DOW[bd]} ({wd['mean'][bd]*100:+.2f}%), worst is {DOW[wdd]} ({wd['mean'][wdd]*100:+.2f}%); the test p is {kw1.pvalue:.2f}. Move sizes differ by weekday with p {('below 0.001' if kw2.pvalue < .001 else format(kw2.pvalue, '.3f'))} (calmest {DOW[int(absr.groupby(absr.index.dayofweek).mean().idxmin())]}).", "4. Calendar effects")
rep.result("weekday return Kruskal p", kw1.pvalue); rep.result("weekday size Kruskal p", kw2.pvalue)

# %%
mo = r.groupby(r.index.month).agg(["mean", "sem"]) * 100
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.bar(mo.index, mo["mean"], yerr=1.96 * mo["sem"], color="#9ecae1", capsize=3); ax.axhline(0, color="k", lw=.6); ax.set_xticks(range(1, 13)); ax.set_xlabel("calendar month"); ax.set_ylabel("average daily return (%)")
nsig = int(((mo["mean"] - 1.96 * mo["sem"] > 0) | (mo["mean"] + 1.96 * mo["sem"] < 0)).sum())
rep.fig(fig, "month_effect", f"Average daily return by month runs from {mo['mean'].min():+.2f}% (month {int(mo['mean'].idxmin())}) to {mo['mean'].max():+.2f}% (month {int(mo['mean'].idxmax())}); {nsig} of 12 months have an interval excluding zero. With about 6 years per month, a month pattern would need to be large to count.", "4. Calendar effects")

# %% [markdown]
# ## 4. Volume and daily range
# **Why:** volume and the high-low range are the extra columns a model could use. They are known to tell about the size of moves, and the question is whether they tell about direction.

# %%
dv = np.log(dev.volume).diff().reindex(r.index); rg = np.log(dev.high / dev.low).reindex(r.index)
rho_v, _ = stats.spearmanr(dv.dropna(), absr.reindex(dv.dropna().index)); rho_r, _ = stats.spearmanr(rg, absr)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
bq = pd.qcut(dv, 10, labels=False); ax[0].bar(range(10), absr.groupby(bq).mean() * 100, color="#756bb1"); ax[0].set_xlabel("decile of the change in volume"); ax[0].set_ylabel("average size of move (%)")
bq2 = pd.qcut(rg, 10, labels=False); ax[1].bar(range(10), absr.groupby(bq2).mean() * 100, color="#31a354"); ax[1].set_xlabel("decile of the day's high-low range"); ax[1].set_ylabel("average size of move (%)")
H["H7"] = verdict("H7 busy days are big days", rho_v > .2, f"Spearman between volume change and size of move is {rho_v:.2f}.")
rep.fig(fig, "volume_range_vs_move", f"The size of the move rises with the change in volume (Spearman {rho_v:.2f}) and with the day's range ({rho_r:.2f}). Both describe how big a day was, and they are measured on the same day, so they are not forecasts.", "5. Volume and range")
rep.result("spearman volume change vs |r|", rho_v)

# %%
dvn = dv.shift(1).reindex(r.index); rn = nxt.reindex(r.index)
ok_ = dvn.notna() & rn.notna()
bq3 = pd.qcut(dvn[ok_], 5, labels=False); g3 = rn[ok_].groupby(bq3).agg(["mean", "sem"]) * 100
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].bar(range(5), g3["mean"], yerr=1.96 * g3["sem"], color="#bcbddc", capsize=3); ax[0].axhline(0, color="k", lw=.6); ax[0].set_xlabel("quintile of yesterday's volume change"); ax[0].set_ylabel("average return today (%)")
ar = absr.shift(1); okk = ar.notna()
bq4 = pd.qcut(ar[okk], 5, labels=False); g4 = absr[okk].groupby(bq4).mean() * 100
ax[1].bar(range(5), g4, color="#e6550d"); ax[1].set_xlabel("quintile of yesterday's move size"); ax[1].set_ylabel("average size of move today (%)")
rep.fig(fig, "yesterday_volume_and_size", f"Yesterday's volume change tells little about today's return (quintile means {g3['mean'].min():+.2f}% to {g3['mean'].max():+.2f}%). Yesterday's move size tells a lot about today's move size: {g4.iloc[0]:.1f}% after the calmest fifth against {g4.iloc[-1]:.1f}% after the wildest fifth.", "5. Volume and range")
rep.result("next-day move size after wildest fifth (%)", g4.iloc[-1]); rep.result("next-day move size after calmest fifth (%)", g4.iloc[0])

# %% [markdown]
# ## 5. Direction, drift and stationarity

# %%
yr = r.groupby(r.index.year).agg(up=lambda s: (s > 0).mean(), n="size")
fig, ax = plt.subplots(figsize=(9, 3.6))
se = np.sqrt(.25 / yr.n); ax.bar(yr.index.astype(str), yr.up * 100, yerr=1.96 * se * 100, color="#9ecae1", capsize=3); ax.axhline(50, color="k", ls="--", lw=.7); ax.set_ylim(35, 65); ax.set_ylabel("days with a rise (%)")
ups = int((r > 0).sum()); bt = stats.binomtest(ups, len(r), .5)
H["H8"] = verdict("H8 more up days than down days", ups / len(r) > .5 and bt.pvalue < .05, f"{ups/len(r)*100:.1f}% of days rise (binomial p {bt.pvalue:.2f}).")
rep.fig(fig, "up_day_share", f"Overall {ups/len(r)*100:.1f}% of days close higher than the day before (binomial p {bt.pvalue:.2f}). By year the share runs from {yr.up.min()*100:.0f}% to {yr.up.max()*100:.0f}%. A model that always says 'up' scores about {max(ups, len(r)-ups)/len(r)*100:.0f}% on direction, so that is the number to beat.", "6. Direction and trend")
rep.result("share of up days (dev)", ups / len(r))

# %%
adf_p = adfuller(lp)[1]; adf_r = adfuller(r)[1]
H["H10"] = verdict("H10 level non-stationary, returns stationary", adf_p > .05 and adf_r < .01, f"ADF p for log price {adf_p:.2f}, for returns {adf_r:.1e}.")
dd_ = dev.close / dev.close.cummax() - 1
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ax[0].plot(dev.index, lp, color="#4c78a8", lw=.9); ax[0].set_ylabel("log close")
ax[1].fill_between(dd_.index, dd_ * 100, 0, color="#e6550d", alpha=.6); ax[1].set_ylabel("drop from earlier peak (%)")
rep.fig(fig, "level_and_drawdown", f"The log price wanders (ADF p {adf_p:.2f}, so no sign of a steady level to return to) while returns are stable (ADF p {adf_r:.0e}). The deepest fall from a peak is {dd_.min()*100:.0f}% ({dd_.idxmin().date()}).", "6. Direction and trend")
rep.result("ADF p log price", adf_p); rep.result("max drawdown dev (%)", dd_.min() * 100)

# %%
roll = pd.concat([r, r.shift(-1)], axis=1).dropna(); roll.columns = ["a", "b"]
rc = roll.a.rolling(180).corr(roll.b)
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.plot(rc.index, rc, lw=1, color="#4c78a8"); ax.axhline(0, color="k", lw=.6); ax.axhspan(-1.96 / np.sqrt(180), 1.96 / np.sqrt(180), color="grey", alpha=.25); ax.set_ylabel("180-day correlation, today vs tomorrow")
share_out = float(((rc > 1.96 / np.sqrt(180)) | (rc < -1.96 / np.sqrt(180))).mean())
rep.fig(fig, "rolling_lag1_corr", f"The 180-day lag-1 correlation swings between {rc.min():+.2f} and {rc.max():+.2f}. It sits outside the grey noise band {share_out*100:.0f}% of the time; with no real link at all, chance would put it there about 5% of the time.", "3. Memory")

# %%
big_up = r > r.quantile(.95); big_dn = r < r.quantile(.05); rest = ~(big_up | big_dn)
cats = {"after top 5% days": nxt[big_up].dropna(), "after bottom 5% days": nxt[big_dn].dropna(), "after all other days": nxt[rest].dropna()}
fig, ax = plt.subplots(figsize=(8, 3.6))
m_ = [v.mean() * 100 for v in cats.values()]; e_ = [1.96 * v.sem() * 100 for v in cats.values()]
ax.bar(list(cats), m_, yerr=e_, color=["#31a354", "#e6550d", "#bdbdbd"], capsize=4); ax.axhline(0, color="k", lw=.6); ax.set_ylabel("average return next day (%)")
rep.fig(fig, "after_big_days", f"After the best 5% of days the next day averages {m_[0]:+.2f}% (interval +-{e_[0]:.2f}); after the worst 5% it averages {m_[1]:+.2f}% (+-{e_[1]:.2f}). Intervals this wide mean the apparent tilt is hard to tell from luck.", "3. Memory")

# %% [markdown]
# ## 6. Scoreboard of the ten guesses

# %%
H_ = {"H1": "no memory in returns", "H2": "move size clusters", "H3": "weekday changes return", "H4": "weekday changes move size", "H5": "heavy tails",
      "H6": "reversal after a move", "H7": "busy days are big days", "H8": "more up days", "H9": "5-day random walk", "H10": "level non-stationary, returns stationary"}
order = [f"H{i}" for i in range(1, 11)]
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.barh([f"{k}: {H_[k]}" for k in order], [1 if H[k] else -1 for k in order], color=["#31a354" if H[k] else "#e6550d" for k in order]); ax.invert_yaxis(); ax.set_xticks([-1, 1]); ax.set_xticklabels(["rejected", "confirmed"])
conf = [k for k in order if H[k]]; rej = [k for k in order if not H[k]]
rep.fig(fig, "hypothesis_scoreboard", f"{len(conf)} of 10 guesses held ({', '.join(conf)}). Rejected: {', '.join(rej) if rej else 'none'}. The ones about memory in returns (H1, H6) are the ones that matter for forecasting direction; the ones about move size (H2, H5, H7) matter for forecasting how wrong we will be.", "7. Verdicts")
for k in order: rep.result(f"hypothesis {k} confirmed", bool(H[k]))
