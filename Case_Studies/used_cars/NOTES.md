
## Kaggle failures and guards
- First Kaggle run stopped at the data stage: my guard expected at least 400,000 rows but the attached copy of the file has 295,451. The guard was a guess from the older public copy (426,880 rows). It is now 250,000 and the notebooks print the real row count, so every number in the report comes from the file that was actually read.
