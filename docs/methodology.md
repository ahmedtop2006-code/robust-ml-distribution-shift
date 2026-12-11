# Research Methodology

**Project:** Robust Machine Learning Under Distribution Shift
**Status:** Phase 1 — methodology design. No experiments have been run. Nothing in this document is a result.

---

## 1. Research question

### Original
> How does distribution shift affect the performance and reliability of different machine learning models?

### Refined
> How do controlled (simulated) and naturally occurring distribution shifts affect the predictive performance and reliability of commonly used classical classifiers on tabular census data?

**What changed and why**

| Element | Change | Reason |
|---|---|---|
| "distribution shift" | Split into *controlled* and *natural* shift | Controlled shift lets us attribute degradation to a known cause; natural shift tests whether findings hold in a real setting. |
| "performance" | Kept, measured with several metrics | One metric (e.g., accuracy) can hide important changes. |
| "reliability" | Made operational: calibration + stability across seeds | "Reliability" is vague unless we say how we measure it. |
| "different models" | Fixed to five classical classifiers | A defined model set makes the comparison reproducible. |
| Scope | Tabular census data (ACSIncome) | Results from one dataset should not be generalised to all ML. |

The core meaning — *effect of shift on performance and reliability across models* — is unchanged.

---

## 2. Research sub-questions

| ID | Sub-question | Answered in phase |
|---|---|---|
| SQ1 | What is each model's in-distribution performance, and how much does it vary across random seeds and data splits? | Baseline, Reproducibility |
| SQ2 | How does performance change as the intensity of controlled **covariate shift** increases? | Robustness experiments |
| SQ3 | How does performance change under controlled **label distribution shift**, and do threshold-dependent and threshold-independent metrics respond differently? | Robustness experiments |
| SQ4 | Does **calibration** (reliability of predicted probabilities) degrade under shift, and does it degrade differently from accuracy? | Robustness experiments, Statistical analysis |
| SQ5 | How do the models perform under **natural** geographic shift (other US states, same survey year)? Temporal shift is excluded because variable coding changed between years (see notebook 05). | Robustness experiments |
| SQ6 | Is the ranking of models by robustness under simulated shift consistent with their ranking under natural shift? *(exploratory)* | Statistical analysis |

---

## 3. Hypotheses

These are **expectations to be tested**, not findings. H5 and H6 were updated after the literature review (`docs/literature_review.md`). Each has a null hypothesis (H0) that the experiment could fail to reject.

| ID | Hypothesis (H1) | Null (H0) | Basis |
|---|---|---|---|
| H1 | Mean performance decreases as covariate shift intensity increases. | Performance does not change with intensity. | General expectation when test inputs move away from the training distribution. |
| H2 | Under pure label shift, accuracy changes more than ROC-AUC. | Accuracy and ROC-AUC change by similar amounts. | Under pure label shift p(x\|y) is unchanged, so ROC-AUC is expected to be stable while accuracy depends on class proportions. |
| H3 | The five models differ in how quickly performance degrades with shift intensity. | Degradation rates are equal across models. | Models make different inductive assumptions. **We make no prediction about which model degrades least.** |
| H4 | Calibration error increases with shift intensity. | Calibration error does not change with intensity. | Probabilities fitted on one distribution need not be calibrated on another. |
| H5 | Model rankings under simulated and natural shift are positively correlated. *(exploratory)* | No association. | With only five models, statistical power is very low; H5 is descriptive. Literature note: natural tabular shift is often dominated by Y\|X (concept) shift (Liu et al., 2023), which our simulations do not include, so agreement may be weak. |
| H6 | Models with higher in-distribution accuracy also tend to have higher accuracy under shift. *(descriptive)* | No association. | Reported for many models and shifts by Miller et al. (2021) and for tabular data by Gardner et al. (2023). Five models only. |

---

## 4. Experimental logic

The design is a **controlled experiment**: change one factor, keep everything else fixed, repeat, and measure.

```
Source data (one state, one year)
        │
        ├── split (fixed per seed) ──► train ──► fit preprocessing + model  (once per seed × model)
        │                          └─► held-out pool
        │
        └── held-out pool ──► resample to create test sets at each shift type × intensity
                              (intensity 0 = unshifted baseline, same size as shifted sets)
                                        │
                                        ▼
                          evaluate the SAME trained model on every test set
                                        │
                                        ▼
               degradation = metric(shifted) − metric(intensity 0), paired by seed
```

| Variable type | Variables |
|---|---|
| Independent (what we change) | Model; shift type; shift intensity |
| Dependent (what we measure) | Performance and calibration metrics (Section 9) |
| Controlled (kept fixed) | See Section 8 |
| Replication | Repeated over a fixed list of random seeds |

**Key design choices**
- **The model is trained once and never sees shifted data.** Only the evaluation data changes. This isolates the effect of shift on a fixed model.
- **Shift is created by resampling, not by editing feature values.** Selecting real rows with a biased probability keeps every test example a real, plausible person. Editing values could create impossible records.
- **Degradation is computed per seed (paired).** Comparing each shifted result to the baseline from the *same* seed removes seed-to-seed noise from the comparison.
- **Natural shift** uses the same trained model, evaluated on 2018 data from six other states (TX, FL, NY, PA, IL, AL), fixed in `configs/experiment_config.yaml` before any model was evaluated under shift. Temporal shift is excluded: occupation codes changed in 2018 and the relationship variable changed in 2019, so a change in performance could reflect recoding rather than real shift.
- **Concept shift** (a change in p(y\|x)) will not be simulated by flipping labels, because that would create false records with no real-world meaning. Any concept shift will come only from natural (temporal or geographic) data and will be discussed as a possible factor, not a confirmed one.

---

## 5. Repository structure

```
robust-ml-distribution-shift/
├── README.md                    # Project overview (full version in a later phase)
├── LICENSE                      # MIT
├── requirements.txt             # Python dependencies
├── .gitignore                   # Excludes data files, caches, large outputs
├── configs/
│   └── experiment_config.yaml   # Seeds, sample sizes, states/years, models, shift settings
├── data/
│   ├── README.md                # How to obtain the data (data itself is NOT committed)
│   ├── raw/                     # Downloaded census files (git-ignored)
│   └── processed/               # Cleaned / sampled data (git-ignored)
├── docs/
│   ├── methodology.md           # This document
│   └── decisions_log.md         # Dated record of every methodological decision and why
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_reproducibility.ipynb
│   ├── 05_distribution_shift.ipynb
│   ├── 06_robustness_experiments.ipynb
│   ├── 07_statistical_analysis.ipynb
│   └── 08_visualization.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loading.py          # Download + load ACSIncome via folktables
│   ├── preprocessing.py         # Leakage-safe sklearn Pipeline / ColumnTransformer
│   ├── models.py                # Model definitions with fixed hyperparameters
│   ├── distribution_shift.py    # Controlled shift functions (resampling-based)
│   ├── metrics.py               # Performance, calibration, degradation metrics
│   └── experiments.py           # Experiment runner over the full matrix
├── results/
│   ├── tables/                  # CSV results, one row per run
│   └── figures/                 # Saved plots
└── tests/                       # Small checks (e.g., shift functions keep test size constant)
```

**Why this structure**
- **Notebooks explain, `src/` does the work.** Logic used by several notebooks lives in `src/` so it is written once and tested once. Notebooks import it and add explanation.
- **Numbered notebooks** show the order of the research workflow.
- **`configs/`** holds every setting that could change a result, so no number is hidden inside code.
- **`data/` is git-ignored.** Census data is large and should be downloaded from the original source with the provided script, not redistributed.
- **`docs/decisions_log.md`** makes the reasoning auditable: a reviewer can see *when* and *why* each choice was made, and confirm it was made before results were seen.

---

## 6. Dataset (summary)

**ACSIncome** (Ding et al., 2021, *Retiring Adult*), accessed with the `folktables` package.
- Task: binary classification — is a person's annual income above $50,000?
- 10 features: age (AGEP), class of worker (COW), education (SCHL), marital status (MAR), occupation (OCCP), place of birth (POBP), relationship (RELP), hours worked per week (WKHP), sex (SEX), race (RAC1P).
- Available for every US state and multiple survey years, so natural geographic and temporal shift can be studied.

Full analysis happens in Phase 1 (`01_dataset_understanding.ipynb`). Facts above come from the dataset documentation and must be re-checked against the actual downloaded data.

---

## 7. Possible data leakage and methodological mistakes

| # | Risk | Why it matters | Prevention |
|---|---|---|---|
| 1 | Fitting scalers/encoders on all data before splitting | Test-set statistics leak into training | Fit the whole `Pipeline` on training data only |
| 2 | Re-fitting preprocessing on shifted test data | Hides the shift by re-normalising it away | Preprocessing is fitted once on train and reused unchanged |
| 3 | Using the test set to choose hyperparameters or models | Test performance becomes optimistic | Use a separate validation split or cross-validation on train only |
| 4 | **Members of the same household in train and test** | Household members share many attributes, so test examples are not independent of training ones | Check whether a household ID (SERIALNO) is available; if yes, use a grouped split |
| 5 | Removing duplicate rows without thinking | In census data, identical rows can be different real people | Count duplicates, report them, decide with a written reason |
| 6 | Choosing shift intensities, states or years after seeing results | Results can be steered toward a desired story | Fix them in the config and decisions log first |
| 7 | Reporting a single run | One split/seed can be unusually lucky or unlucky | Repeat over a fixed seed list; report mean ± std |
| 8 | Different test-set sizes across shift levels | Smaller sets have noisier metrics, which looks like a shift effect | Resample every test set to the same size |
| 9 | Relying on accuracy with imbalanced classes | Accuracy can stay high while minority-class performance collapses | Also report balanced accuracy, F1, ROC-AUC |
| 10 | Ignoring survey weights (PWGTP) | Unweighted samples do not represent the US population | State this as a limitation; conclusions are about the sample, not the population |
| 11 | Running many comparisons and reporting only significant ones | Inflated false-positive rate | Plan comparisons in advance; adjust or report all of them |
| 12 | Treating sensitive attributes carelessly | Ethical risk and possible bias | Decide explicitly (and document) whether SEX and RAC1P are model inputs; use them for subgroup checks |

---

## 8. What must be kept constant between experiments

| Kept constant | Why |
|---|---|
| Source data (state, year) and the training set for a given seed | Differences must come from the shift, not from new training data |
| Feature set | Adding/removing features changes what the model can learn |
| Preprocessing pipeline and its fitted parameters | Otherwise preprocessing changes become confounded with shift |
| Model hyperparameters | Tuning per condition would mix tuning effects with shift effects |
| Seed list | Every condition is evaluated on the same set of random splits |
| Test-set size across intensities | Removes sample-size effects on metric variance |
| Decision threshold (0.5 unless justified otherwise) | Threshold changes alter accuracy independently of shift |
| Metric definitions and code | Same function computes every number |
| Software versions | Library updates can change default behaviour |

---

## 9. What to measure to assess robustness

| Measure | What it tells us |
|---|---|
| Accuracy | Overall correctness (easy to communicate, sensitive to class balance) |
| Balanced accuracy | Average recall per class, robust to imbalance |
| F1 (positive class, macro) | Precision–recall balance |
| ROC-AUC | Ranking quality, independent of threshold |
| Brier score, log loss | Quality of predicted probabilities |
| Expected Calibration Error (ECE) | Whether predicted probabilities match observed frequencies |
| Absolute degradation | metric(shifted) − metric(baseline), per seed |
| Relative degradation | Absolute degradation ÷ baseline metric |
| Degradation curve / area under it | Summary of degradation across all intensities |
| Std across seeds | Stability of each model |
| Worst-case performance | The lowest result across shifts — important for reliability |
| Measured shift magnitude (domain-classifier AUC) | How different the shifted test set actually is from the training data, independent of the nominal intensity |

Note: SVM does not natively output probabilities. Probability-based metrics for SVM require a calibration method (e.g., Platt scaling), which will be documented.

---

## 10. Hypothesis vs. result

| | Hypothesis | Result |
|---|---|---|
| When written | Before the experiment | After the experiment |
| Source | Theory, prior literature, reasoning | Files in `results/tables/` produced by code in this repository |
| Language | "We expect…", "If X, then Y…" | "We observed…", "Mean accuracy was… (± std, n seeds)" |
| Can be wrong? | Yes — that is the point of testing it | It is a measurement; its *interpretation* can be wrong |
| Example | "Under label shift, accuracy may change more than ROC-AUC." | *(none yet — no experiments have been run)* |

**Rules for this project**
1. Every number in the report must be traceable to a results file and a run configuration.
2. A hypothesis is never described as confirmed without the corresponding experiment.
3. "Not significant" means "no evidence of a difference in this experiment", not "no difference".
4. Explanations of results are labelled as *possible explanations* unless an experiment tests them directly.
