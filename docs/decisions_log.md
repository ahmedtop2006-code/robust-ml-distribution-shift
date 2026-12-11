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
| 2026-12-11 | Exclude temporal shift from the main experiments (future work) | Compare 2018 with other years | Verified: 2018 SOC occupation codes start in 2018 (2010 SOC before); RELP replaced by RELSHIPP from 2019; no standard 2020 1-year data | Final |
| 2026-12-11 | Natural shift: 2018 data from TX, FL, NY, PA, IL (five most populous after CA) and AL (lower-income state) | Random states; all states | Same coding as training; large samples; geographic and economic variety; fixed before evaluation | Final |
| 2026-12-10 | Exclude SEX and RAC1P from model inputs by default (configurable); keep them for subgroup evaluation | Include them | Study is about robustness, not fairness interventions; exclusion does not remove proxies (POBP, OCCP) | Default — confirm with supervisor |
| 2026-12-10 | Keep duplicate rows | Drop duplicates | EDA: 501 feature-identical groups have both target values, so duplicates are likely distinct people | Final |
| 2026-12-10 | Keep all rows flagged as outliers | Remove IQR outliers | WKHP flags come from the spike at 40 h; extreme values plausible or likely top-coded | Final |
| 2026-12-10 | 60/20/20 split grouped by household (SERIALNO), stratified by target | Random split | EDA: 73.9% of people share a household with someone else in the data | Final |
| 2026-12-10 | Imputer kept in pipeline as safeguard (median / most frequent, fitted on train) | No imputer | No missing values in CA 2018, but other domains may have them | Final |
| 2026-12-10 | One-hot encoding with min_frequency=0.1% and handle_unknown="infrequent_if_exist" | Plain one-hot; target encoding | Many rare OCCP/POBP codes; unseen codes likely under geographic shift; avoids target-encoding leakage risk | Final |
| 2026-12-10 | SCHL treated as numeric (ordered) and scaled | One-hot | Codes are ordered; limitation: assumes roughly equal spacing | Final |
| 2026-12-10 | Same preprocessing (incl. scaling) for all five models | Model-specific preprocessing | Keeps the comparison fair; scaling does not affect tree models | Final |
| 2026-12-10 | Train every model on the same stratified sample of 10,000 rows from the training split | Full training split (~117k) | SVM/KNN scale poorly and models are retrained many times; same sample keeps comparison fair. Limitation: lower absolute performance possible | Final |
| 2026-12-10 | Light tuning: one hyperparameter per model, 3–4 values, selected by validation ROC-AUC | No tuning; extensive grid search | Avoids comparing a well-configured model with a poorly configured one; test set never used for selection | Final |
| 2026-12-10 | SVM probabilities via Platt scaling (CalibratedClassifierCV, sigmoid, 5-fold, ensemble=False) | SVC(probability=True) | Explicit and equivalent; probability=True is deprecated in newer scikit-learn | Final |
| 2026-12-10 | Next phase added: literature review and supervisor proposal before shift experiments | Proceed directly to experiments | Grounds the study in prior work and lets the supervisor shape the design early | Final |
| 2026-12-11 | Covariate shift by mixture: fraction α ∈ {0, .1, .25, .5, .75, 1} of the test set drawn from one subpopulation (older workers, part-time, low education) | Generic percentages; editing feature values; exponential tilting | Interpretable intensity; selection on x keeps p(y\|x); α=0 is the unshifted case | Final |
| 2026-12-11 | Label shift to positive rates {0.10, 0.20, 0.30, source, 0.50, 0.60, 0.70} by class-stratified resampling | One direction only | Keeps p(x\|y); covers both directions within pool limits | Final |
| 2026-12-11 | Shifted test sets of 5,000 rows at every level, drawn without replacement | 10,000 rows | Largest size feasible for every level (part-time subgroup); equal size keeps metric noise equal | Final |
| 2026-12-11 | Measure shift magnitude with a domain classifier (logistic regression, 5-fold CV ROC-AUC, no labels) | Report intensity only | Model-independent check that intensity reflects real distributional difference | Final |
| 2026-12-11 | Position the project as a small-scale replication-and-extension study, not a new benchmark | Claim novelty | TableShift and WhyShift already study natural shift on ACS data | Final — discuss with supervisor |
| 2026-12-11 | Add H6 (ID accuracy vs accuracy under shift) and revise expectation for H5 | Keep original hypotheses | Literature: accuracy-on-the-line; prevalence of Y\|X shift in tabular data | Final |
| 2026-12-11 | Characterize the type of natural shift (covariate vs conditional) before comparing it with simulated shift | Compare performance only | WhyShift shows shift type changes conclusions | Final |
| 2026-12-11 | Fix hyperparameters to those selected in notebook 03 (`BASELINE_PARAMS`) for all later phases | Re-tune per seed or per condition | Performance changes must not be caused by re-tuning | Final |
| 2026-12-11 | Reproducibility over 10 seeds; each seed changes the grouped split, the training sample and the model seed | Vary only model seeds | Split variance is often the dominant source (Bouthillier et al., 2021) | Final |
| 2026-12-11 | Separate variance sources: all seeds (A), model seed only (B), test-set bootstrap (C), grouped 5-fold CV (D) | Report one overall std | Lets the report say where variability comes from instead of assuming it | Final |
| 2026-12-11 | Make no claim about the cause of the earlier 98.3% observation | Attribute it to distribution shift | Its code, data and settings are not available | Final |
| 2026-12-11 | Robustness matrix: 5 models × 29 evaluation sets (reference, 15 covariate, 7 label, 6 natural) × 10 seeds; each model trained once per seed on unshifted data | Retrain per condition | Measures how a fixed, deployed model responds to shift | Final |
| 2026-12-11 | Degradation = metric(shifted) − metric(reference), paired by seed and model; reference = random 5,000-row source sample | Compare with notebook 03 baseline | Same size and same seed remove noise from the comparison | Final |
| 2026-12-11 | Store the full results table inside notebook 06 (printed CSV) | Download files manually | Colab files are lost when the runtime ends; the notebook is saved to GitHub | Final |
| 2026-12-11 | Statistical unit = seed (n = 10); paired comparisons; t-based 95% CIs; per-seed slopes for dose–response | Treat test rows as replicates; test every condition | Respects the design; avoids false precision and multiple-testing inflation | Final |
| 2026-12-11 | One planned test family (H3): Friedman + Holm-corrected Wilcoxon; H5 and H6 descriptive only | Tests for every hypothesis | Five models give almost no power for correlations | Final |
