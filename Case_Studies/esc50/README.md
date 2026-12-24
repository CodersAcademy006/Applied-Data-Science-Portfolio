# ESC-50: telling 50 everyday sounds apart

**Question.** Given five seconds of ordinary sound (a dog, rain, a chainsaw, a sneeze), which of 50 kinds of sound is it? A phone or a hearing aid that reacts to a smoke alarm or breaking glass needs this.

**Data.** [ESC-50](https://github.com/karoldvl/ESC-50): 2,000 clips of 5 seconds, 40 per class, 50 classes in 5 groups (animals, natural soundscapes, human non-speech, interior or domestic, exterior or urban). Every clip was cut from a longer recording on freesound.org. The authors split the clips into 5 folds and ask users to cross validate on those folds. Licence CC BY-NC 3.0 (credit the authors, no commercial use), so this repo contains code and charts only. `get_data.py` downloads the audio fresh.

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
Heavy parts (decoding 2,000 clips, augmentation copies, the CNN) are meant for the Kaggle runner in `kaggle/` (CPU, private kernel `srijan1upadhyay/esc50-case-study`).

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
TODO-after-run: final exam accuracy and range, development accuracy, best dumb rule, size of the random-split leak, augmentation verdicts, CNN against classic, most confused pairs. All numbers come from `reports/results.json` after the Kaggle run; none are written here before that.

## Limits
- One dataset with 2,000 clips: ranges are wide and class bars rest on 8 exam clips each.
- Noise tests use white noise only.
- The CNN is trained from scratch with a time budget and no pre-training.
- Some source recordings appear in more than one fold (count is computed in notebook 00); the exam is checked against that in notebook 03.
