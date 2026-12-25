# Hotel booking cancellations: who will cancel, and what to trust

**Data source:** [Kaggle, jessemostipak/hotel-booking-demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

Data: Hotel Booking Demand (119,390 bookings from a city hotel and a resort hotel in Portugal, arrivals July 2015 to August 2017). 37.0% were cancelled. Issue #12.

## What I found
- Two columns give the answer away. `reservation_status` matches the target exactly, and its date column separates cancelled from kept bookings in 95% of cases. Both are filled in after the outcome, so I left them out of every model.
- Four more columns (parking, room change, booking changes, special requests) are only filled in later. Adding them lifts AUC from 0.832 to 0.888, which looks great and cannot be used at booking time. The main model uses booking-time columns only.
- I split by time. Practice data is arrivals up to the end of 2016 (78,589 rows) and the exam is all of 2017 (40,619 rows), opened once.
- Exam AUC is 0.837 (practice CV 0.840). PR-AUC is 0.787. Lead time alone gets 0.655 on the exam.
- Logistic regression scores about the same as LightGBM on ranking (0.830 against 0.832 in CV) and has better Brier and log loss. LightGBM was picked on AUC and its lead is far inside the fold-to-fold spread, so I do not claim it is better.
- A recent training window (the last 3 to 9 months) scores about 0.02 higher than all history, but that is inside the spread of 0.057. It is a small hint of drift and I kept all history.

## The Non Refund trap
Non Refund bookings cancel 99% to 100% of the time in this data, which is very odd for a deposit that costs the guest money. They make up about 10% of the exam rows and fill the top tenth of the model's scores, so numbers like "100% of the top tenth cancel" and the money view flatter the model. Leaving them out, exam AUC is 0.779. With the example costs (gain 80 per resold room, relocation cost 150, both assumed) the model is worth 8,563 per 1,000 exam bookings with them and 515 without. I do not make a causal claim about deposits.

## Other cautions
- 31,994 rows (27%) repeat an earlier row exactly. I kept them. Exam AUC is 0.760 on rows with no twin inside the exam and 0.836 on rows with no exact copy in the practice data.
- The raw cancel rate moves from month to month and the exam predictions run about 5 points too low on average (the Resort about 9 points).
- Calibration fixes did not help on the exam (Brier 0.1585 before, 0.1607 after the isotonic fix).

## How to run
Notebooks in `notebooks/` run in order 00 to 03. `reports/report.html` and `reports/report.pdf` hold all 54 figures with their takeaways, and `reports/results.json` holds the headline numbers. The full Kaggle run took about 10 minutes. Tests: `pytest tests` (sample mode). The raw file is not in the repo; `get_data.py` fetches it.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
