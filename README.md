# Robust Machine Learning Under Distribution Shift

An undergraduate research project measuring how controlled and natural distribution shifts affect the performance and reliability of five classical classifiers on US census income data.

> **Status:** experiments and analysis complete; under supervisor review. Not peer-reviewed or published. See [Current status](#current-status).

**Read first:** [research report (PDF)](docs/research_report.pdf) · [discussion](docs/discussion.md) · [methodology](docs/methodology.md) · [decisions log](docs/decisions_log.md) · [literature review](docs/literature_review.md)

---

## Motivation

Models are usually evaluated on test data drawn from the same distribution as their training data. Once deployed, they often meet a different population — another region, another period, another mix of people. This project asks what happens to standard classifiers when that assumption breaks, using shifts whose type and size are controlled by design alongside real differences between US states.

## Research question

**How do controlled and naturally occurring distribution shifts affect the predictive performance and reliability of commonly used classical classifiers on tabular census data?**

| ID | Sub-question |
|---|---|
| SQ1 | What is in-distribution performance, and how much does it vary across seeds and splits? |
| SQ2 | How does performance change as controlled covariate shift intensity increases? |
| SQ3 | How does performance change under controlled label shift; do accuracy and ROC-AUC respond differently? |
| SQ4 | Does calibration degrade under shift, and differently from accuracy? |
| SQ5 | How do models perform under natural geographic shift (other US states, same year)? |
| SQ6 | Do robustness rankings under simulated shift match those under natural shift? |

## Objectives

1. Build a leakage-safe, reproducible pipeline for a public census benchmark.
2. Create graded covariate and label shifts by resampling real records, with measured shift magnitude.
3. Compare five model families on performance **and** calibration under controlled and natural shift.
4. Separate evidence from speculation when interpreting results.

## Main findings

All values are means over 10 seeds; full results, confidence intervals and tests are in [notebook 07](notebooks/07_statistical_analysis.ipynb) and the [report](docs/research_report.pdf).

- **Accuracy can point the wrong way.** Under covariate shift towards part-time or low-education workers, accuracy *rose* for every model (up to +0.11) while balanced accuracy *fell* (up to −0.21), because these subgroups contain few high earners.
- **Label shift preserved ranking but not calibration.** ROC-AUC stayed within ±0.004 from 10% to 70% positives; accuracy changed exactly as predicted from each model's per-class recalls (mean absolute error 0.007); calibration error rose by up to about 0.18.
- **Natural shift caused consistent, moderate losses.** In six other states, balanced accuracy fell by 0.017–0.039 and calibration error rose for every model; losses were largest where the share of high earners differed most from California's, but the drop in ROC-AUC shows the change is not label shift alone.
- **Simulation did not reliably predict reality.** Rank agreement between controlled and natural shift was ρ = 0.30 overall (0.90 for older-worker shift, −0.10 for part-time shift).
- **No single model was most robust.** Logistic regression lost least under controlled covariate shift; differences under natural shift were small.

![Change in accuracy and balanced accuracy under controlled covariate shift](results/figures/fig02_covariate_accuracy_vs_balanced.png)

## Dataset

**ACSIncome** (Ding et al., 2021) from the 2018 American Community Survey, accessed with [`folktables`](https://github.com/socialfoundations/folktables). Task: predict whether annual personal income exceeds $50,000 for people over 16 who worked and reported income.

- **Source domain:** California 2018 — 195,665 people, 10 features, positive rate 0.41.
- **Natural-shift domains:** Texas, Florida, New York, Pennsylvania, Illinois, Alabama (2018).
- **Model inputs:** age, hours worked, education level, class of worker, marital status, occupation, place of birth, household relationship. Sex and race are excluded from the inputs.
- Data are downloaded from the US Census Bureau when the notebooks run and are **not** stored in this repository (see [`data/README.md`](data/README.md)).

## Methodology

- **Leakage-safe preprocessing:** one scikit-learn pipeline fitted on training data only; rare and unseen category codes grouped; identical preprocessing for every model.
- **Household-grouped split:** 60/20/20, stratified by target; no household appears in two splits (73.9% of people share a household with someone else in the data).
- **Training:** each model is trained once per seed on unshifted data and evaluated **unchanged** on every shifted test set.
- **Fixed in advance:** models, hyperparameters, shift levels, test-set size and target states were fixed and logged before any model was evaluated under shift ([decisions log](docs/decisions_log.md)).

### Models

| Model | Setting (light tuning on validation ROC-AUC) | Why included |
|---|---|---|
| Logistic regression | C = 1 | Linear, probabilistic reference |
| Decision tree | max depth 5 | Rule-based, high variance |
| Random forest | 200 trees, max depth 20 | Averaged ensemble |
| K-nearest neighbours | k = 51 | Local, distance-based |
| SVM (RBF) | C = 1; Platt-scaled probabilities | Non-linear, maximum-margin |

All models are trained on the same stratified 10,000-row sample per seed (SVM and KNN scale poorly with data size).

### Distribution shift methodology

Shifts are created only by **choosing which real rows enter a 5,000-row test set** — no value or label is edited.

| Shift | How | Levels |
|---|---|---|
| Covariate | Fraction α of the test set drawn from one subgroup: older workers (age ≥ 55), part-time (< 35 h/week), high-school diploma or less | α ∈ {0.1, 0.25, 0.5, 0.75, 1.0} |
| Label | Positive-class rate set, sampling uniformly within each class | 0.10, 0.20, 0.30, source (≈ 0.41), 0.50, 0.60, 0.70 |
| Natural | Random samples from six other states, same year | TX, FL, NY, PA, IL, AL |

Concept shift is not simulated (it would require falsifying labels). Temporal shift is excluded because occupation codes (2018) and the relationship variable (2019) changed between survey years. Shift magnitude is checked with a domain classifier.

### Evaluation metrics

Accuracy, balanced accuracy, F1, ROC-AUC, Brier score, log loss and expected calibration error (ECE). Robustness is measured as the change from an unshifted reference of the same seed and size, plus area under the degradation curve, worst case and stability across seeds. Statistical analysis uses the seed (n = 10) as the unit, 95% confidence intervals, and one planned test family (Friedman + Holm-corrected Wilcoxon).

## Repository structure

```
robust-ml-distribution-shift/
├── configs/experiment_config.yaml   # Seeds, sizes, shift levels, target states
├── data/README.md                   # How the data are obtained (data not committed)
├── docs/
│   ├── research_report.pdf          # Full report (19 pages)
│   ├── methodology.md               # Questions, hypotheses, design, leakage risks
│   ├── decisions_log.md             # Every decision, dated, with alternatives and reasons
│   ├── literature_review.md         # 14 sources and how they shaped the design
│   └── discussion.md                # Findings, evidence vs speculation, limitations
├── notebooks/                       # Run in order; each saved with its outputs
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_reproducibility.ipynb
│   ├── 05_distribution_shift.ipynb
│   ├── 06_robustness_experiments.ipynb
│   ├── 07_statistical_analysis.ipynb
│   └── 08_visualization.ipynb
├── results/
│   ├── figures/                     # fig01–fig11
│   └── tables/                      # Raw results (1,450 evaluations) and analysis tables
├── src/
│   ├── data_loading.py              # ACSIncome filter and target, made explicit
│   ├── preprocessing.py             # Grouped split and leakage-safe pipeline
│   ├── models.py                    # Five models and fixed hyperparameters
│   ├── metrics.py                   # All metrics, including ECE
│   ├── distribution_shift.py        # Shift functions and shift measurement
│   ├── experiments.py               # Experiment runner
│   ├── analysis.py                  # Seed-level statistics
│   └── plotting.py                  # Shared figure style
├── tests/test_distribution_shift.py # Property tests for the shift functions
└── requirements.txt
```

## Experimental workflow

| Notebook | Phase | Output |
|---|---|---|
| 01 | Dataset understanding | Data profile; decisions on duplicates, households, encoding |
| 02 | Preprocessing | Leakage checks; reproducible grouped split |
| 03 | Baseline models | Light tuning; unshifted performance |
| 04 | Reproducibility | Variability across 10 seeds and its sources |
| 05 | Shift design | Shift levels checked before evaluation; state profiles |
| 06 | Robustness experiments | 1,450 evaluations; raw results table |
| 07 | Statistical analysis | Confidence intervals, tests, hypothesis verdicts |
| 08 | Visualization | Figures 1–11 |

## Reproducibility

**Google Colab (recommended):** open any notebook from GitHub in Colab and choose *Runtime → Run all*. Each notebook clones this repository and installs `folktables` itself. Notebook 06 takes about 50 minutes; notebooks 07 and 08 only read saved results.

**Locally:**
```bash
git clone https://github.com/ahmedtop2006-code/robust-ml-distribution-shift.git
cd robust-ml-distribution-shift
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests            # property tests for the shift functions
jupyter notebook                  # then run notebooks/01 ... 08 in order
```

Every random step takes an explicit seed; hyperparameters, shift levels and target states are fixed in `src/` and `configs/`. Results in this repository were produced with scikit-learn 1.6.1 on Google Colab.

## Current status

| Done | Ongoing / not done |
|---|---|
| Pipeline, experiments, statistical analysis, figures, report | Review by the supervisor |
| Literature review (focused, 14 sources) | A deeper, systematic literature search |
| | Any peer-reviewed publication — none so far |

## Limitations

One dataset, task and year; five classical models trained on 10,000 rows; light tuning; a fixed 0.5 threshold; single-feature covariate shifts; six target states only; unweighted survey data; sex and race excluded but proxies remain; 10 seeds, so correlations across five models are descriptive. Details in [`docs/discussion.md`](docs/discussion.md#limitations).

## Future work

Correcting for label shift (re-estimating the base rate) and checking whether calibration recovers; training in-state models to measure concept shift; using all states to test simulated-vs-natural agreement with real statistical power; temporal shift with validated code crosswalks; gradient boosting and full-size training data; multivariate covariate shift.

## Technologies

Python · scikit-learn · pandas · NumPy · SciPy · Matplotlib · seaborn · folktables · Jupyter / Google Colab · pytest

## References

Key references (full list in the [literature review](docs/literature_review.md)): Ding et al. (2021), *Retiring Adult*; Gardner et al. (2023), *TableShift*; Liu et al. (2023), *WhyShift*; Koh et al. (2021), *WILDS*; Lipton et al. (2018); Miller et al. (2021); Ovadia et al. (2019); Moreno-Torres et al. (2012).

## License

Code: [MIT](LICENSE). Data: US Census Bureau ACS PUMS, obtained through `folktables`; subject to the Census Bureau's terms.
