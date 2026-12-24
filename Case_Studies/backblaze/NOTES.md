# Backblaze project: working notes
Plain notes on decisions, plus what the real Kaggle run showed and what looked wrong.

- Time scale is drive age in days from SMART 9 (power-on hours / 24). The files start at one date, so each drive enters at its own age (delayed entry). The smoke run showed why: assuming everyone starts at age 0 makes survival look far too good.
- A drive seen for n days contributes n days of exposure, at risk on ages (age_in, age_out]. Failure happens at age_out.
- Two passes over the files: pass 1 reads a few columns of every row for the per-drive table, pass 2 keeps all rows of failed drives and a hashed 1-in-40 sample of healthy drives with weight 40. Failed drives are fully kept, so the sample is unbiased once weighted.
- Different bits of the serial-number hash drive the healthy sample, the exam-drive split and the folds, so the three draws are independent.
- 30-day label: y = 1 if failure comes 1 to 30 days after the reading. The failure-day row is dropped. Healthy rows are used only up to last date minus 30 days. A drive counts as failing in drive-level numbers only if some evaluated row has y = 1.
- Split: development = early days of 60% of drives, a 30-day gap, exam = last 35% of days of the other 40% of drives. Notebook 02 never reads the exam rows and freezes its choices in reports/chosen.json.
- Guards added while building: empty KM curves for small makers are skipped with a note, the weight column is a leak (never a feature), junk capacity -1 rows are dropped, maker codes use a fixed order so development and exam agree.

## What the rerun showed (all from reports/results.json and the figure captions)
- Data size is plausible for two quarters. Pass 1 saw 318,426 drives in the Q1 files and 327,906 distinct drives once Q2 was added and 2,128 failures; 1,555,741 daily rows were kept (every row of failed drives plus 1 healthy drive in 40, weight 40). The fleet estimate runs from about 297,000 to 312,000 drives over 181 days with no missing days. The yearly failure rate of 1.37% sits close to the roughly 1.4% quarterly rates Backblaze publishes (my memory of their reports; I did not check it).
- Columns: all SMART ids the code relies on exist and are filled. SMART 1, 3, 4, 5, 7, 9, 10, 12, 192, 193, 194, 197, 198, 199 are filled in over 90% of kept rows; 240, 241 and 242 are filled for roughly 64%, 42% and 42%; 187, 188, 190 and 191 are filled for only about a third of rows because only some makers report them (figure 23). 42 columns (21 SMART ids, raw and normalized) were empty everywhere and dropped. No model feature is all missing. In the full run 13, 179, 181, 182, 201, 211, 212 and 245 were empty even though some of them appeared in the smoke sample.
- The logistic regression fills missing values with zero, so for makers that do not report 187 or 188 it reads "not measured" as "no errors". Boosted trees keep them as missing.
- Groups: 77 models, 4 makers with enough drives plus "Other". Small models are flagged by the funnel plot (64 of 77 models fall outside the range chance would give, which suggests the models really differ). The capacity bar chart caption only names sizes with at least 100 drive-years (11 of 12 sizes; the 1 TB size is left out). The 0 TB group (capacity code that rounds to zero) passes that bar with 0 failures, so its 0.00% rate has a range up to about 0.2% (figure 20).
- Exam size: 381 failing exam drives and 179,555 exam rows. That is enough to separate the model from "no skill" (average precision 0.075 against 0.0010) but the champion and the any-of-five rule overlap in average precision (range 0.053 to 0.160 for the champion, figure 42), so the exam cannot rank them on that measure. The other model family (boosted trees, 0.039) scored below the champion.

## Fixes confirmed by the rerun (figures opened and checked against captions)
1. Exam tail: the weekly alert chart (figure 45) now runs 3.1 to 3.5 alerts per 1,000 drive-days (mean 3.3), the same as the exam alert rate in figure 43. Before it ran up to 398. The exam base rate now matches development (no-skill 0.0010 against 0.0012 on development).
2. Development dollars: doing nothing costs $34,389 per 1,000 drive-years on development data (figure 40), against $31,360 on the exam (figure 52). Before it said $149,595, about 6.7 times too high. The chosen alert budget did not change (5 alerts per 1,000 drive-days); the frozen threshold moved from 0.0321 to 0.0298 after the development labels and dollar tables were rebuilt.
3. Tie-aware bootstrap: the any-of-five rule now has bootstrap median average precision 0.034 against 0.029 on the full exam (figure 42). Before it was 0.061 against 0.043. A small gap remains, most likely a small upward bias of redrawn samples (not tested); the figure 42 caption quotes the full-exam number and uses the bootstrap only for ranges.
4. Chart cosmetics (figures 19, 20, 40, 52) read correctly now.

## Things still open
1. Cox cross-check: the hand fit and lifelines on the 40,000-drive subset still differ by 112.9 (results key "cox hand vs lifelines max abs coef diff"). The new side-by-side printout in notebook 01 shows who diverged: lifelines gives -110.7 for "SMART 197 above 0 on day 1" and negative maker coefficients (-1.33, -0.34, -0.19) where the hand fit gives +2.22 and +0.50, +0.53, +0.50. The hand fit agrees with the full-data hazard ratios (SMART 197 above zero: log ratio 2.31 on all drives, 2.22 on the subset), so lifelines is the fit that diverged. Cross-check on made-up data with the same layout (delayed entry, a rare flag, 160 failures): lifelines and the hand fit agree to three decimals. The real-data subset has still not produced a converged lifelines fit; notebook 01 now retries with smaller steps and prints both log-likelihoods. Awaiting rerun.
2. Training without weights scores higher (0.106) than with weights (0.068) in the boosted-trees ablation, a gap of 0.039 against a fold spread of 0.007. Dropping maker and size also scores higher (0.079) than the full set (0.068). Both gaps are larger than the spread. Weights of about 270 on healthy rows probably make the fit noisy at this thinning; that is a guess and untested. The chosen model is logistic regression, so the frozen exam choice does not depend on it.
3. The exam average precision range for the champion is skewed (0.053 to 0.160 around 0.075) and the precision curve starts with a spike at 1.0 (figure 41), which suggests a few drive redraws move the top of the ranking (not tested). Treat the range as wide and lopsided.
4. SHAP pushes for SMART 198 reach about +110 log-odds in figure 56, and the top-10% average is +27 log-odds. The logistic regression uses raw counts, so a very large count extrapolates linearly. The caption now says so (awaiting rerun); a log of the counters before fitting would tame this and is left as a follow-up.
5. Healthy-row thinning (figure 35): 10% of healthy rows scores higher than all of them, so thinning does not cost accuracy at this size. The old caption said it cost some; code fixed to say what the numbers show (awaiting rerun).
6. Partial dependence (figure 57) uses only 3 to 5 grid points per column, so the curves are straight lines between few dots. Cosmetic.
7. Age curve: the drop in survival between ages 5 and 6 (figure 12) and the hazard ratio of 4.2 for drives aged 5 and up mix age with batch. Old drives are a different set of models than young ones, so this holds for this fleet in this window.
8. The H4 verdict (big drives do not fail more) and the Cox capacity ratio of 1.19 per 4 TB point in opposite directions. Both are computed correctly; the Cox number holds maker and first-day counters fixed, the simple comparison does not.
9. The permutation-versus-SHAP rank correlation fell from 0.82 to 0.42; the verdict is now "partly agree". Both methods put SMART 198, 197 and 187 on top; SMART 242 gets a negative permutation drop but a large SHAP value.
10. The exam alert rate (3.3) sits 34% below the budget of 5; the figure 43 caption called that "stable" and now (awaiting rerun) says the percentage and calls anything beyond 20% shifted.

## Plotting fixes made after reading the new figures, awaiting rerun
- Figure 41: alarm-level dots now use the colour of their own line (before the rule dot was orange and the age-only dot green, mismatching the legend).
- Figure 45: right axis label no longer clipped, right axis starts at zero, dates rotated.
- Figure 43 caption wording (open item 10), figure 35 caption (item 5), figure 56 caption and x axis (item 4), notebook 01 Cox retry and log-likelihood print (item 1). The notebooks `.py` files are changed; the committed `.ipynb` and `reports/` still show the pre-fix figures and captions for these.

## Notebook run times (Kaggle CPU, full data)
| notebook | seconds |
|---|---|
| 00_what_we_have | 32 |
| 01_audit_and_eda | 67 |
| 02_models_on_development_data | 64 |
| 03_final_exam_and_interpretation | 42 |
All four are close to the 60 s target. The long stage is the data build (2,857 s: two passes over about 2 GB of daily files). Speed-up candidate: cache the parquet files as a Kaggle dataset after the first run so reruns skip it. Total run 3,827 s including smokes (smoke data stage 378 s).

## Code fixed, awaiting rerun
See the plotting list above.
