# Literature Review

**Project:** Robust Machine Learning Under Distribution Shift
**Status:** First version (December 2026). Focused, not systematic. Sources were located with web searches and checked against their official pages (conference proceedings, arXiv, journal). Summaries are based on abstracts and official summaries; **each paper should be read in full before the final report.**

---

## 1. Purpose and scope

This review answers four questions that shape the project:

1. How is distribution shift defined and classified?
2. What is already known about shift on **tabular** data, and on **ACSIncome** in particular?
3. What is known about **reliability** (calibration) under shift, and about how shift can be **measured**?
4. Which methodological pitfalls (leakage, evaluation variance) does the literature warn about?

The final section explains how the findings change this project's hypotheses and how the project should be positioned.

---

## 2. Definitions and taxonomy

- **Dataset shift** is the general case where the joint distribution of inputs and outputs differs between training and test. The edited volume by Quiñonero-Candela et al. (2009) is a standard reference; it treats **covariate shift** — only the input distribution changes — as a central special case.
- **Moreno-Torres et al. (2012)** review the inconsistent terminology in the field and propose a unifying framework that distinguishes **covariate shift**, **prior probability (label) shift** and **concept shift**. This project follows their taxonomy.
- **Covariate shift and importance weighting.** Shimodaira (2000) is the classic reference for correcting covariate shift by reweighting training examples. Correction methods are outside this project's scope (we measure degradation, we do not correct it), but the reference anchors the definition.
- **Label shift.** Lipton, Wang and Smola (2018) define label shift as a change in p(y) while p(x | y) stays fixed, and propose Black Box Shift Estimation (BBSE) to estimate the new label distribution from a classifier's confusion matrix. Their definition is the one used for our controlled label shift, and it is the theoretical basis for our hypothesis H2.

**Implication:** our three shift types are standard, well-defined categories. Our controlled covariate shift must keep p(y | x) fixed and our controlled label shift must keep p(x | y) fixed; Phase 8 must document how the resampling design achieves this.

---

## 3. Natural distribution shift benchmarks

### 3.1 WILDS (Koh et al., 2021)
A benchmark of real-world ("in-the-wild") shifts across domains such as hospitals, camera traps, time and location. Standard training gives substantially lower out-of-distribution (OOD) than in-distribution (ID) performance, and existing robustness methods do not close the gap. The authors motivate the benchmark by noting that earlier work retrofitted datasets with **artificial** shifts that need not represent real ones.
**Relevance:** this directly motivates our comparison of simulated and natural shift (SQ6). WILDS is mostly image/text data, not tabular.

### 3.2 Retiring Adult / folktables (Ding et al., 2021)
Introduces the ACS prediction tasks we use (including ACSIncome). The data span multiple years and all US states, which the authors highlight as enabling the study of **temporal shift and geographic variation**, and their paper includes initial empirical observations on the role of distribution shift.
**Relevance:** source of our dataset and the justification for using other states/years as natural shift.

### 3.3 TableShift (Gardner, Popović and Schmidt, 2023)
A distribution-shift benchmark of 15 tabular binary classification tasks, including tasks built on ACS data via folktables. Main reported findings:
1. a **linear trend between ID and OOD accuracy**;
2. domain-robustness methods can reduce shift gaps but **at the cost of lower ID accuracy**;
3. a **strong relationship between the shift gap and shifts in the label distribution**.
**Relevance:** the closest existing large-scale study. Finding 3 supports studying label shift explicitly; finding 1 suggests a new hypothesis (H6, below).

### 3.4 WhyShift (Liu, Wang, Cui and Namkoong, 2023)
Studies natural shifts in tabular datasets (including ACS Income, Public Coverage and Mobility) over many model configurations. Main reported finding: **Y|X shifts (changes in the conditional relationship, i.e., concept shift) are the most prevalent** type in their tabular testbed, in contrast to the literature's focus on covariate shift. In a later version the authors report that robust algorithms perform **no better than vanilla methods** and that performance varies strongly by shift type.
**Relevance — important:** natural geographic/temporal shift in ACS Income may be dominated by concept shift, while our controlled shifts are covariate and label shifts (we deliberately do not simulate concept shift). This gives a concrete reason to expect that **simulated shift may not predict natural shift well** — it sharpens SQ6 rather than undermining it.

---

## 4. Relationship between in-distribution and out-of-distribution performance

**Miller et al. (2021), "Accuracy on the Line"**: across many models and shifts (mostly image datasets), OOD accuracy is strongly and linearly correlated with ID accuracy; the correlation is weaker for some **synthetic** shifts and for some datasets.
Together with TableShift's finding 1, this suggests checking whether, in our project, models with higher ID accuracy also have higher accuracy under shift. With only five models the check is descriptive.

---

## 5. Reliability: calibration under shift

- **Ovadia et al. (2019)** benchmark predictive uncertainty under dataset shift (mostly deep learning, several data modalities). They report that traditional **post-hoc calibration falls short under shift**, even though it works well on i.i.d. data.
  **Relevance:** supports measuring calibration (ECE, Brier, log loss) under shift, and is relevant to our SVM, whose probabilities come from post-hoc Platt scaling.
- **Niculescu-Mizil and Caruana (2005)** explain why averaging methods such as random forests have difficulty predicting probabilities near 0 and 1: variance in the base models pushes predictions away from the extremes.
  **Relevance:** offers a literature-based *possible* explanation for the higher ECE of Random Forest observed in our baseline (Phase 4). It remains a possible explanation; we did not test it.

**Gap (cautious):** in our limited search, most calibration-under-shift evidence concerns deep learning. Evidence for classical tabular classifiers under **controlled** shift intensities appeared less common. This needs confirmation with a more thorough search before any claim is made.

---

## 6. Measuring the magnitude of shift

**Rabanser, Günnemann and Lipton (2019), "Failing Loudly"**: an empirical study of methods for detecting dataset shift, across covariate and label perturbations of varying magnitude. A two-sample-testing approach using a pretrained classifier for dimensionality reduction performed best; classifier-based detection performed well with plenty of data but poorly in low-data settings.
**Relevance:** supports our plan to quantify shift magnitude with a domain classifier (classifier AUC for "shifted vs. unshifted"), and warns that this works best with enough samples — our shifted test sets must be large enough.

---

## 7. Methodological rigor

- **Kapoor and Narayanan (2023)** show that data leakage is a widespread cause of reproducibility failures in ML-based science (affecting at least 294 papers across 17 fields in their survey), and provide a taxonomy of leakage types.
  **Relevance:** supports the leakage-safe design of Phases 1–3 (grouped split, train-only preprocessing).
- **Bouthillier et al. (2021)** model the sources of variance in ML benchmarks and find that variance from **perturbing the train/test split** is much larger than variance from random initialization. They recommend randomizing as many sources of variation as possible and preferring multiple random splits to a fixed test set.
  **Relevance:** directly justifies the reproducibility phase: repeating over seeds **that change the split**, not only model seeds.

---

## 8. Synthesis: what is known and what is open

| Topic | What the literature reports | Open / relevant for this project |
|---|---|---|
| Shift taxonomy | Covariate, label, concept shift are standard (Moreno-Torres et al., 2012) | — |
| Natural shift in tabular / ACS data | Already benchmarked at scale (TableShift; WhyShift) | We are **not** the first to study shift on ACSIncome |
| Type of natural tabular shift | Y\|X (concept) shift most prevalent (WhyShift) | Do our controlled X- and Y-shifts reflect natural behaviour? |
| ID vs OOD | Strong linear trend (Miller et al.; TableShift) | Does it hold for five classical models under controlled shift? |
| Label shift and shift gap | Strong relationship (TableShift) | Does accuracy degrade more than ROC-AUC under pure label shift (H2)? |
| Calibration under shift | Post-hoc calibration fails under shift (Ovadia et al., deep learning) | Behaviour of classical tabular models' calibration under graded shift |
| Evaluation variance | Split variance dominates (Bouthillier et al.) | Report mean ± std over splits |

---

## 9. Implications for this project

### 9.1 Positioning (honest novelty statement)
This project should be presented as a **small-scale, transparent replication-and-extension study**, not as a new benchmark or a new method:
- **Replication:** natural shift on ACSIncome with standard classical models, in the spirit of TableShift and WhyShift.
- **Extension:** (a) graded, *controlled* covariate and label shift on the same data and models; (b) calibration measured alongside performance; (c) an explicit comparison between simulated and natural shift.
Any novelty claim must wait for a more thorough literature search and the supervisor's view.

### 9.2 Changes to hypotheses (to be added to `docs/methodology.md`)
- **H5 (revised expectation):** because natural tabular shift may be dominated by Y|X shift (WhyShift), the agreement between simulated and natural robustness rankings may be **weak**. H5 remains exploratory.
- **H6 (new):** models with higher in-distribution accuracy will also tend to have higher accuracy under shift (based on Miller et al., 2021; Gardner et al., 2023). Descriptive only, five models.

### 9.3 Changes to methods
- Natural shift analysis should try to describe *which kind* of shift is present (e.g., compare covariate distributions and conditional positive rates between states/years), following WhyShift's emphasis on characterizing shift type.
- Shifted test sets must be large enough for the domain-classifier shift measure (Rabanser et al.).
- Reproducibility seeds must change the data split (Bouthillier et al.).

---

## 10. Limitations of this review
- Focused review of 14 sources, not a systematic review.
- Summaries rely on abstracts and official summaries; full papers must be read.
- The search was time-limited; relevant work on calibration of classical models under shift may have been missed.
- To be discussed and extended with the supervisor.

---

## References

1. Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., & Lawrence, N. D. (Eds.) (2009). *Dataset Shift in Machine Learning*. MIT Press.
2. Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). A unifying view on dataset shift in classification. *Pattern Recognition*, 45(1), 521–530. https://doi.org/10.1016/j.patcog.2011.06.019
3. Shimodaira, H. (2000). Improving predictive inference under covariate shift by weighting the log-likelihood function. *Journal of Statistical Planning and Inference*, 90(2), 227–244.
4. Lipton, Z., Wang, Y.-X., & Smola, A. (2018). Detecting and correcting for label shift with black box predictors. *Proceedings of ICML*, PMLR 80, 3122–3130. https://proceedings.mlr.press/v80/lipton18a.html
5. Koh, P. W., Sagawa, S., et al. (2021). WILDS: A benchmark of in-the-wild distribution shifts. *Proceedings of ICML*, PMLR 139, 5637–5664. https://proceedings.mlr.press/v139/koh21a.html
6. Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021). Retiring Adult: New datasets for fair machine learning. *Advances in NeurIPS 34*. https://arxiv.org/abs/2108.04884
7. Gardner, J., Popović, Z., & Schmidt, L. (2023). Benchmarking distribution shift in tabular data with TableShift. *Advances in NeurIPS 36 (Datasets and Benchmarks)*. https://arxiv.org/abs/2312.07577
8. Liu, J., Wang, T., Cui, P., & Namkoong, H. (2023). On the need for a language describing distribution shifts: Illustrations on tabular datasets. *Advances in NeurIPS 36 (Datasets and Benchmarks)*. https://arxiv.org/abs/2307.05284
9. Miller, J., Taori, R., Raghunathan, A., Sagawa, S., Koh, P. W., Shankar, V., Liang, P., Carmon, Y., & Schmidt, L. (2021). Accuracy on the line: On the strong correlation between out-of-distribution and in-distribution generalization. *Proceedings of ICML*, PMLR 139, 7721–7735. https://proceedings.mlr.press/v139/miller21b.html
10. Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J., Lakshminarayanan, B., & Snoek, J. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *Advances in NeurIPS 32*. https://arxiv.org/abs/1906.02530
11. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of ICML 2005*.
12. Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). Failing loudly: An empirical study of methods for detecting dataset shift. *Advances in NeurIPS 32*. https://proceedings.neurips.cc/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html
13. Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
14. Bouthillier, X., Delaunay, P., Bronzi, M., et al. (2021). Accounting for variance in machine learning benchmarks. *Proceedings of MLSys 3*. https://arxiv.org/abs/2103.03098
