# Backblaze project: working notes
Plain notes on decisions. Findings and failures from the real run go here (TODO-after-run).

- Time scale is drive age in days from SMART 9 (power-on hours / 24). The files start at one date, so each drive enters at its own age (delayed entry). The smoke run showed why: assuming everyone starts at age 0 makes survival look far too good.
- A drive seen for n days contributes n days of exposure, at risk on ages (age_in, age_out]. Failure happens at age_out.
- Two passes over the files: pass 1 reads a few columns of every row for the per-drive table, pass 2 keeps all rows of failed drives and a hashed 1-in-40 sample of healthy drives with weight 40. Failed drives are fully kept, so the sample is unbiased once weighted.
- Different bits of the serial-number hash drive the healthy sample, the exam-drive split and the folds, so the three draws are independent.
- 30-day label: y = 1 if failure comes 1 to 30 days after the reading. The failure-day row is dropped. Healthy rows are used only up to last date minus 30 days. A drive counts as failing in drive-level numbers only if some evaluated row has y = 1.
- Split: development = early days of 60% of drives, a 30-day gap, exam = last 35% of days of the other 40% of drives. Notebook 02 never reads the exam rows and freezes its choices in reports/chosen.json.
- Guards added while building: empty KM curves for small makers are skipped with a note, the weight column is a leak (never a feature), junk capacity -1 rows are dropped, maker codes use a fixed order so development and exam agree.
