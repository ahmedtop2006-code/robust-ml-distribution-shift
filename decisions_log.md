# Decisions Log

A dated record of methodological decisions. Each entry is written **before** the related results are seen.

| Date | Decision | Alternatives considered | Reason | Status |
|---|---|---|---|---|
| 2026-12-10 | Use **ACSIncome** (folktables) as the dataset | Covertype, Wine Quality, UCI HAR | Contains natural geographic and temporal shift; documented benchmark built for this kind of study; binary target suits all five models; mixed numeric/categorical features | Final |
| 2026-12-10 | Study both **controlled** and **natural** shift | Controlled shift only | Controlled shift isolates causes; natural shift tests real-world relevance | Final |
| 2026-12-10 | Create controlled shift by **resampling real rows**, not editing values | Adding noise / editing feature values | Keeps every test record realistic | Final |
| 2026-12-10 | Do **not** simulate concept shift by flipping labels | Synthetic label flipping | Would create false records with no real-world meaning | Final |
| 2026-12-10 | Source domain: California, 2018 | Other large states | Large sample; commonly used in folktables examples | Proposed — confirm in Phase 1 |
| 2026-12-10 | Reproduce the ACSIncome filter and target explicitly in `src/data_loading.py` | Use folktables' built-in task object | Every step is visible and explainable; same definition as the documented task | Final |
| 2026-12-10 | Treat integer-coded ACS variables as categorical (except AGEP, WKHP numerical; SCHL ordinal) | Treat all integers as numbers | Codes are labels, not quantities | Final |
| 2026-12-10 | Keep SERIALNO (household ID) and PWGTP (weight) as metadata, not features | Drop them | Needed to check household leakage and to document the weighting limitation | Final |
| 2026-12-10 | Do not explore other states/years during EDA | Explore all domains together | Prevents choosing natural-shift targets based on what looks convenient | Final |
| — | Verify ACS coding changes across survey years before temporal shift | — | Variable codes (e.g., occupation, relationship) can change between years | Pending |
| — | Target states and years for natural shift | — | To be fixed before running experiments | Pending |
| — | Whether SEX and RAC1P are model inputs | Include / exclude | Ethical and methodological trade-off; discuss with supervisor | Pending |
| — | Training sample size (SVM and KNN scale poorly) | — | To be set in Phase 3 based on runtime | Pending |
| — | Shift intensity levels | 0/5/10/20/30% or other | Must be justified in Phase 5 | Pending |
