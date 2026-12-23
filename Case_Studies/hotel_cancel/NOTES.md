# Hotel cancellations: working notes

Plain notes in the order I found things. The notebooks have the evidence; this is the short version.

## Notebook 00: reading the raw file
- 119,390 bookings, 32 columns, two hotels (City and Resort), arrivals July 2015 to August 2017. 37.0% were cancelled.
- reservation_status is the target spelled differently (Canceled 43,017 + No-Show 1,207 = all the 1s, Check-Out 75,166 = all the 0s). Pure leak, excluded.
- reservation_status_date is the cancel date for cancelled bookings: 95% of them have it before arrival, 0% of kept ones do. Leak, excluded.
- adr: 1,959 zeros (92% of the Complementary segment, so free stays, kept with a flag), 1 negative (-6.38, dropped), 1 value of 5,400 (next highest 510, dropped).
- Text NULL hides 94% of company, 14% of agent, 488 country cells; children has 4 NA. Agent and company become yes/no flags.
- 403 rows have 0 adults, 180 have no guests at all (dropped).
- Portugal is 41% of bookings, top 5 countries 73%. Lead time 0 to 737 days, 3,148 bookings (2.6%) over a year; kept.
- 2015 has only July to December. Split by time.
- Quick looks before writing notebook 01 (to be tested properly there): car parking spaces are 0 for every cancelled booking, and the assigned room differs from the reserved room for 18.8% of kept bookings against 1.8% of cancelled ones. Both look like information that only exists after the outcome. Non-refundable deposits cancel 99.4% of the time, almost all of them Portuguese group and offline-agent bookings, which smells like a data quirk.

## Run setup
- Mac is short on memory and disk, so only smoke runs (20,000 real rows, one thread, outputs to /tmp/hotel_smoke) happen locally via smoke.sh. Full runs happen on a private Kaggle kernel (kaggle/ folder).

## Notebook 01 (authored, smoke-run on 20,000 rows only, not yet run in full)
- Written: cleaning log, duplicates (31,994 exact twins on the full file, kept, 69% of Groups rows in the smoke sample), single-column AUC leak check, late-info columns (parking, room change, booking changes, special requests) excluded from the main model, ten guesses with computed verdicts, drift by hotel and month on practice data only (2015-2016), mutual information ranking.
- Smoke-run numbers (sample, to be replaced by the full run): Non Refund cancels 99%, which contradicted my guess that deposits cut cancelling.
