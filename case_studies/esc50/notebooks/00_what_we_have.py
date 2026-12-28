# %% [markdown]
# # ESC-50, part 0: what is actually in this folder of sounds?
#
# **The question.** Given five seconds of everyday sound (a dog, rain, a chainsaw, someone sneezing) can a program say which of 50 kinds of sound it is? A phone that hears a smoke alarm or breaking glass while you sleep needs exactly this.
#
# **The data.** ESC-50 is 2,000 short recordings, 40 for each of 50 sound types, each cut from a longer recording on freesound.org. The authors put every clip into one of **5 folds** and say clearly: use the folds for cross validation, do not shuffle. Licence is CC BY-NC 3.0 (non-commercial, credit the authors), so this repo shows charts only and downloads the audio fresh with `get_data.py`.
#
# **Why start by looking and listening with the eyes.** A sound file is just a long list of numbers. If I draw a few of them I can see things a model would never tell me: clips that are mostly silence, clips cut off at the loud end, clips that look alike because they came from one recording.
#
# **Words used in this notebook**
# * **Waveform**: air pressure over time. Tall means loud.
# * **Sample rate**: how many numbers per second. CD quality is 44,100 per second.
# * **Fold**: one of five groups the authors made. Clips cut from the same original recording are meant to stay together in one fold.
# * **Source file** (`src_file`): the freesound id of the original long recording a clip was cut from.
# * **Digital silence**: stretches that are exactly zero. Short clips were padded with it to reach 5 seconds.

# %%
import sys, pathlib, warnings, os
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import SMOKE, OUT, AUDIO, load_meta, build_cache, audit_frame
from audio import load_clip, SR
from plots import gallery, bar_by_class, super_legend, class_table, SUPER_COLORS, pct
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT)
print("smoke sample" if SMOKE else "full data", "| audio folder", AUDIO)
meta = load_meta()
print(meta.shape)
meta.head(8)

# %% [markdown]
# ## 1. The first look: the table that comes with the audio
# **Why:** the file name carries facts too. `1-100032-A-0.wav` means fold 1, source recording 100032, take A, class number 0. I check that the table and the file names agree before I trust either.

# %%
fn = meta.filename.str.extract(r"^(\d+)-(\d+)-([A-Z])-(\d+)\.wav$").astype(object)
agree = ((fn[0].astype(int) == meta.fold) & (fn[1].astype(int) == meta.src_file) & (fn[2] == meta["take"]) & (fn[3].astype(int) == meta.target))
print("file names that match their table row:", int(agree.sum()), "of", len(meta))
meta.dtypes.to_frame("type").join(meta.isna().sum().rename("empty cells")).T

# %% [markdown]
# **Note 1.** Every file name agrees with its table row, so fold, source and class can be read from either place. (If this ever prints fewer, the first thing to fix is the download.)
#
# **Note 2.** The 50 classes sit in 5 groups of 10 in the class numbering: animals, natural soundscapes, human non-speech sounds, interior or domestic sounds, exterior or urban noises. I add that group as the column `super`. It is useful later for asking which *kinds* of sound get mixed up.

# %% [markdown]
# ## 2. Decode every clip once
# **Why:** all later numbers (loudness, silence, spectrograms, hand-made features) come from one pass over the audio. It is saved to a cache so notebooks 01 to 03 do not repeat it. Every clip is turned into a 22,050 per second signal of exactly 5 seconds, with a 64-band mel spectrogram (a picture of pitch over time on the scale human ears use).

# %%
with stage("decode all clips", 3600):
    cache = build_cache(meta)
au = audit_frame(cache)
print({k: sorted(au[k].unique().tolist())[:6] for k in ["sr", "n_samples"]})
au.describe().T[["min", "50%", "max"]]

# %% [markdown]
# **Note 3.** Sample rate and length are printed above from the file headers. If every clip really has the same rate and length, one fixed-size input works for all of them, and I do not need padding or cutting rules. I do not assume it, the next cell asserts it loosely.

# %%
rates, lens = au.sr.unique(), au.n_samples.unique()
same = len(rates) == 1 and len(lens) == 1
print("one sample rate:", rates.tolist(), "| one length:", lens.tolist())
assert au.n_samples.median() > 0.5 * SR * 5, "clips are much shorter than 5 s: check the download"
rep.result("clips", len(meta)); rep.result("classes", int(meta.target.nunique())); rep.result("sample rate (Hz)", float(au.sr.median()))
rep.result("all clips same length", bool(same)); rep.result("seconds per clip", float(au.n_samples.median() / au.sr.median()))

# %% [markdown]
# ## 3. How balanced is it, class by class and fold by fold?
# **Why:** the authors promise 40 clips per class, 8 per class in each fold. If so, plain accuracy is a fair score (a coin-flip guess gets 1 in 50) and every fold is as hard as every other in class mix.

# %%
ct = class_table(meta)
tab = pd.crosstab(meta.category, meta.fold).reindex(ct.category)
fig, ax = plt.subplots(figsize=(6.5, 9))
im = ax.imshow(tab.values, cmap="Blues", vmin=0, aspect="auto")
ax.set_yticks(range(len(tab))); ax.set_yticklabels([c.replace("_", " ") for c in tab.index], fontsize=7); ax.set_xticks(range(tab.shape[1])); ax.set_xticklabels([f"fold {c}" for c in tab.columns])
for i in range(tab.shape[0]):
    for j in range(tab.shape[1]): ax.text(j, i, tab.values[i, j], ha="center", va="center", fontsize=6)
ax.set_title("Clips per class (rows) and official fold (columns)"); ax.grid(False); plt.colorbar(im, ax=ax, fraction=.04)
per_class = meta.groupby("target").size()
rep.fig(fig, "class_fold_counts", f"Cells run from {tab.values.min()} to {tab.values.max()} clips; classes have {per_class.min()} to {per_class.max()} clips in total ({len(meta)} clips, {meta.target.nunique()} classes), so a random guess scores about {pct(1/meta.target.nunique(),1)} and plain accuracy is a fair score {'because every cell is equal' if tab.values.min()==tab.values.max() else 'though the cells are not all equal'}.", "What is in the folder")

# %% [markdown]
# ## 4. Looking at the sounds
# **Why:** one waveform per class, in a 5 by 5 gallery. Each panel shows the first clip of that class in fold 1. I am looking for: short bursts (dog, door knock) against steady noise (rain, engine), flat stretches (padding), and flat tops (clipping).

# %%
def draw_wave(ax, i, cat):
    x, _, _ = load_clip(AUDIO / meta.filename[i]); t = np.arange(len(x)) / SR
    ax.plot(t, x, lw=.4, color="#222"); ax.set_ylim(-1, 1); ax.set_xlim(0, 5); ax.set_xticks([0, 5]); ax.set_yticks([]); ax.tick_params(labelsize=6); ax.grid(False)
shown = []
for k, sub, fig in gallery(meta, draw_wave, title="Waveforms, 5 seconds each, same vertical scale (-1 to 1)"):
    peaks = np.array([au.peak[meta.index[meta.target == t][0]] for t in sub.target])
    rep.fig(fig, f"waveform_gallery_{k+1}", f"Classes {sub.category.iloc[0].replace('_',' ')} to {sub.category.iloc[-1].replace('_',' ')}: some look like single bursts and some like steady bands. The quietest of these panels peaks at {peaks.min():.2f} of full scale and the loudest at {peaks.max():.2f}.", "What is in the folder")
    shown.append(k)

# %% [markdown]
# **Note 4.** The waveform tells me the *shape in time* but almost nothing about the *pitch*. A dog bark and a door knock are both a burst. For pitch I need the spectrogram (part 1).

# %% [markdown]
# ## 5. How loud is each clip, and how much of it is just silence?
# **Why:** recordings were made by many people with many microphones. If loudness is all over the place I must not feed raw amplitude to a model as if it were comparable. And exact-zero padding changes every average I take over time.

# %%
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
axs[0].hist(au.peak, bins=40, color="#4c78a8"); axs[0].set_xlabel("highest sample in the clip (1.0 = full scale)"); axs[0].set_ylabel("clips")
axs[1].hist(20 * np.log10(np.maximum(au.rms, 1e-6)), bins=40, color="#54a24b"); axs[1].set_xlabel("average loudness (dB below full scale)")
axs[2].hist(au.silent_frame_frac, bins=40, color="#e45756"); axs[2].set_xlabel("share of the clip that is silent")
at_one = float((au.peak > 0.99).mean()); spread_db = float(np.percentile(20*np.log10(np.maximum(au.rms,1e-6)), 95) - np.percentile(20*np.log10(np.maximum(au.rms,1e-6)), 5))
rep.fig(fig, "peak_loudness_silence", f"{pct(at_one)} of clips reach full scale at their highest point, yet the typical loudness of the middle 90% of clips still spans {spread_db:.0f} dB; {pct((au.silent_frame_frac>0.25).mean())} of clips are more than a quarter silence.", "What is in the folder")

# %%
ct2 = ct.copy(); sil = au.assign(target=meta.target).groupby("target").silent_frame_frac.mean().reindex(ct.target).values
fig, ax = plt.subplots(figsize=(12, 3.8)); order = bar_by_class(ax, ct2, sil, "average share of clip that is silent"); super_legend(ax, "upper right")
ax.set_title("Digital silence by class, most silent on the left")
hi = [ct2.category[i].replace("_", " ") for i in order[:3]]; lo = [ct2.category[i].replace("_", " ") for i in order[-3:]]
rep.fig(fig, "silence_by_class", f"Padding is a property of the class: {hi[0]}, {hi[1]} and {hi[2]} average {pct(sil[order[0]])} to {pct(sil[order[2]])} silence while {lo[-1]}, {lo[-2]} and {lo[-3]} are close to {pct(sil[order[-1]])}. A model that just measured 'how much silence' would already know something about the class, which is why part 1 tests it.", "What is in the folder")

# %% [markdown]
# **Note 5.** Short sounds (a dog bark, a door knock) are cut out and padded with zeros to fill 5 seconds. That is a real shortcut for a model: length of silence is not a property of the sound itself. In notebook 02 I test whether averaging only over the non-silent frames beats plain averages.

# %% [markdown]
# ## 6. Who made these clips: one source can give many clips
# **Why:** this is the big trap in audio. If two clips are cut from the same recording (same dog, same room, same microphone), a model can win by recognising the *recording* itself, which says nothing about the *sound*. The authors keep clips of one source in one fold. I count it myself to check.

# %%
per_src = meta.groupby("src_file").size()
folds_per_src = meta.groupby("src_file").fold.nunique()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
vc = per_src.value_counts().sort_index(); axs[0].bar(vc.index.astype(str), vc.values, color="#4c78a8"); axs[0].set_xlabel("clips cut from one source recording"); axs[0].set_ylabel("source recordings")
vc2 = folds_per_src.value_counts().sort_index(); axs[1].bar(vc2.index.astype(str), vc2.values, color=["#54a24b"] + ["#e45756"] * (len(vc2) - 1)); axs[1].set_xlabel("folds a source recording appears in"); axs[1].set_ylabel("source recordings")
multi = folds_per_src[folds_per_src > 1]; rows_multi = int(meta.src_file.isin(multi.index).sum())
rep.fig(fig, "clips_per_source", f"{len(per_src)} source recordings give {len(meta)} clips ({pct((per_src==1).mean())} of sources give a single clip, the busiest gives {per_src.max()}). {'Every source stays inside one fold.' if len(multi)==0 else f'{len(multi)} sources appear in more than one fold ({rows_multi} clips): the folds are close to source-clean with exceptions, so I keep every error bar clustered by source.'}", "What is in the folder")
rep.result("source recordings", int(len(per_src))); rep.result("sources spanning more than one fold", int(len(multi))); rep.result("clips from sources spanning folds", rows_multi)

# %%
cls_per_src = meta.groupby("src_file").target.nunique()
take_tab = meta["take"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.bar(take_tab.index, take_tab.values, color="#4c78a8"); ax.set_xlabel("take letter in the file name"); ax.set_ylabel("clips")
rep.fig(fig, "take_letters", f"Take A is {pct(take_tab.get('A',0)/len(meta))} of all clips; later letters mean the same source recording gave several clips ({int((meta['take']!='A').sum())} clips are take B or later). A source recording belongs to one class only in {pct((cls_per_src==1).mean())} of cases, so the class label is a property of the source.", "What is in the folder")

# %% [markdown]
# **Note 6.** I wrote down before looking: *"every source recording stays in one fold."* The count above is the verdict (printed in the figure caption). Whatever it says, the right validation uses the official folds and the cluster bootstrap in notebook 03 resamples whole source recordings, so repeated clips of one source cannot make a result look more certain than it is.
#
# **Reading list for part 1.** Mel-spectrogram gallery, hypotheses written first and checked in code, the sound-alike map of the 50 classes.

# %%
print(rep.count(), "figures so far")
rep.result("figures after notebook 00", rep.count())
