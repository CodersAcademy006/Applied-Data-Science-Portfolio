# ESC-50: telling 50 everyday sounds apart

**Data source:** [ESC-50 repository](https://github.com/karoldvl/ESC-50)

**Question.** Given five seconds of ordinary sound (a dog, rain, a chainsaw, a sneeze), which of 50 kinds of sound is it? A phone or a hearing aid that reacts to a smoke alarm or breaking glass needs this.

**Data.** [ESC-50](https://github.com/karoldvl/ESC-50): 2,000 clips of 5 seconds, 40 per class, 50 classes in 5 groups (animals, natural soundscapes, human non-speech, interior or domestic, exterior or urban). Every clip was cut from a longer recording on freesound.org. The authors split the clips into 5 folds and ask users to cross validate on those folds. Licence CC BY-NC 3.0 (credit the authors, no commercial use), so this repo contains code and charts only. `get_data.py` downloads the audio fresh.

## What is different here
Most ESC-50 notebooks fit a CNN and report one average over the five official folds. This study is built around one question they skip: **how much of a good-looking score is the model recognising a recording it has already heard?** Clips cut from one long recording sound alike, so a random split lets the model meet a near twin of every test clip. Notebook 02 scores the same models under three splits (official folds, recording-grouped, plain random) and counts, for every test clip, whether its nearest training clip is from the same recording. Fold 5 stays sealed behind a code guard, and every range redraws whole recordings. Plain CNN accuracy would not show any of this.

## What makes this study audio-specific
- **Spectrograms first.** Sounds become mel spectrograms (pitch over time on the scale ears use). Two galleries show one clip of every class.
- **Hand-made numbers against a small CNN.** 207 numbers per clip (MFCC averages and spreads, band levels, brightness, noisiness, loudness shape) feed classic models; a small CNN reads the spectrogram picture directly.
- **Validation that matches real use.** Clips cut from one recording sound alike, so a random split lets a model recognise the recording. Notebook 02 measures how much, using the official folds, a recording-grouped split and a plain random split.
- **A sealed exam.** Folds 1-4 are for development. Fold 5 is opened once, in notebook 03, after the final choice is written to a file. A helper raises an error if development code touches fold 5.
- **Uncertainty by recording.** Bootstrap ranges redraw whole source recordings, because clips of one recording are not independent.
- **Silence-aware features.** Short sounds are padded with exact zeros; averages over the non-silent frames are compared with plain averages.
- **Which classes sound alike.** A class-average tree and a closest-pairs chart are drawn on folds 1-4, then compared with the mistakes on the exam.
- **Augmentation test.** Shift and gain, noise and speed copies of training clips, scored on clean clips and on clips with added noise.

## Run it
```
python get_data.py --sample            # 100 real clips for a quick check (about 45 MB)
ESC_SAMPLE=1 python -m pytest -q tests
python run_notebooks.py --smoke        # all four notebooks on the sample, output in /tmp/esc50_smoke
python get_data.py                     # full data (about 600 MB download), local only if you have the room
python run_notebooks.py --full
python build_report.py                 # reports/report.html and report.pdf
```
Decoding 2,000 clips took about 4 minutes and the whole run under 8 minutes on one thread. The CNN is meant for the Kaggle runner in `kaggle/` (CPU, private kernel `srijan1upadhyay/esc50-case-study`); the results above came from a local Mac run without the CNN.

## Layout
| Path | What |
|---|---|
| `get_data.py` | download (full or 100-clip sample), no raw data committed |
| `src/audio.py` | mel spectrogram, MFCC, hand-made features and augmentations in numpy and scipy |
| `src/data.py`, `src/models.py`, `src/cnn.py`, `src/plots.py` | cache, folds and the sealed-fold guard; models and bootstrap; small CNN (torch optional); plotting helpers |
| `notebooks/00_what_we_have.py` | files, file names, balance, waveforms, silence, sources per fold |
| `notebooks/01_audit_and_eda.py` | spectrogram galleries, 10 hypotheses with computed verdicts, sound-alike map |
| `notebooks/02_models_on_training_folds.py` | baselines, leakage test, silence-aware features, tuning, ablation, augmentation, CNN |
| `notebooks/03_sealed_fold_and_errors.py` | the exam, bootstrap by recording, confusions, calibration, noise, permutation and SHAP |
| `build_report.py`, `run_notebooks.py`, `kaggle/` | report builder, notebook runner, Kaggle kernel |

## Results
All numbers come from `reports/results.json` (66 figures, every caption computed from the numbers). Run locally on a Mac, one thread.
- **Final exam (fold 5, 400 clips, opened once):** 62.0% accuracy, 95% range 56.9% to 67.4% (ranges redraw whole source recordings). Guessing gives 2.0%, the best dumb rule (nearest class average) 39.2%.
- **Development (folds 1-4):** 62.6%, inside the exam range. The final model is logistic regression on 207 hand-made numbers plus shift-and-gain copies of the training clips. SVM and plain logistic regression cannot be told apart from it on the exam.
- **Top-3 and top-5:** 83.8% and 89.5%. 27.0% of wrong answers land in the right one of the five groups (animals, soundscapes, ...).
- **Size of the random-split leak:** a plain random split scores 12.2 points above the official folds with the SVM. For 20.1% of test clips under a random split the closest training clip is from the same recording; with the official folds it is 0.0%.
- **Silence-aware averages:** +2.5 points, better in 4 of 4 folds.
- **Augmentation:** shift and gain gains 1.0 point on clean clips. Noise copies lift accuracy at 0 dB noise from 4.5% to 17.0% on fold 4 (clean: 65.0% against 67.2%).
- **Hypotheses in notebook 01:** 6 confirmed, 4 rejected (for example, 9.75% of clips are clipped, far more than the guessed 1%).
- **Mistakes:** most confused pair is door wood creaks and fireworks. The sound-alike map built on folds 1-4 predicts exam mistakes only weakly (rank correlation -0.29, closer classes are confused a bit more often). The model is overconfident by 9.7 points.
- **Two importance methods disagree:** permutation says mel bands matter most, SHAP ranks them last (rank correlation -0.37). Read the group ranking with care.
- **CNN:** not run. torch is not installed in the Mac environment and the Mac had no room for it, so there is no CNN against classic comparison. The code and Kaggle runner exist; the CNN cells print that they were skipped.

## Limits
- One dataset with 2,000 clips: ranges are wide and class bars rest on 8 exam clips each.
- Noise tests use white noise only.
- The CNN was not run in this version (see Results).
- The leak is measured with 207 hand-made numbers; a CNN could leak more or less.
- Some source recordings appear in more than one fold (count is computed in notebook 00); the exam is checked against that in notebook 03.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
