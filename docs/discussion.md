# Discussion

**Project:** Robust Machine Learning Under Distribution Shift
**Basis:** notebooks 04 (reproducibility), 06 (robustness experiments), 07 (statistical analysis) and 08 (figures). Every number below comes from those notebooks; no new results are introduced here.

**How to read this document.** Each finding is stated in four layers, always in this order:
**Evidence** (what the data show, with numbers) → **Comparison across models** → **Possible explanations**, each labelled *supported* (tested in this project), *consistent* (agrees with the data but not tested) or *speculative* (plausible, no direct evidence) → **What would test it**.

---

## Finding 1 — Under covariate shift, accuracy and balanced accuracy can point in opposite directions

**Evidence.** When the test set is moved towards part-time workers or people with a high-school diploma or less, accuracy *rises* for every model (at full shift, part-time +0.080 to +0.108; low education +0.035 to +0.048), while balanced accuracy *falls* (−0.068 to −0.125 and −0.129 to −0.190 per unit α; all 95% CIs exclude zero). Under older-worker shift, both fall (Figure 2; notebook 07, Section 2).

**Comparison across models.** Logistic regression loses the least balanced accuracy under all three shifts (e.g., low education −0.129 [−0.136, −0.122] vs decision tree −0.190 [−0.232, −0.149]). Holm-corrected tests show LR loses less than random forest and SVM under part-time and low-education shift in 10 of 10 seeds.

**Possible explanations.**
- *Supported:* the shifted subgroups contain far fewer high earners (positive rate 0.13 for part-time and 0.18 for low education, vs 0.41 overall; notebook 05). Inside these subgroups, recall on high earners falls sharply (e.g., part-time: 0.27–0.50 vs 0.71–0.77 without shift) while recall on the others rises (Figure 3). Accuracy is dominated by the now-larger low-income class, so it rises; balanced accuracy weights both classes equally, so it falls.
- *Consistent:* the models' decision threshold (0.5) was set for a 41% base rate; within low-income subgroups, few people cross it, so high earners there are missed.
- *Speculative:* logistic regression may degrade less because a smooth, additive decision function extrapolates more gradually into regions where the training data are sparse, while trees create sharp boundaries learned from few examples. Not tested.

**Limits.** Each covariate shift changes one feature at a time; real populations change on several features together. The subgroups were chosen for interpretability, not sampled from real deployment scenarios.

**What would test it.** Re-tuning the threshold or recalibrating within each subgroup and checking whether balanced accuracy recovers; multi-feature covariate shifts.

---

## Finding 2 — Label shift preserves ranking but breaks calibration, and accuracy follows a simple formula

**Evidence.** Across positive rates from 10% to 70%, mean change in ROC-AUC stays within ±0.0043 for every model, while accuracy changes by up to ±0.036 (Figure 4). The difference |Δ accuracy| − |Δ ROC-AUC| is positive with a CI above zero for four models; for KNN there is no evidence of a difference. ECE rises by about 0.14–0.18 when the positive rate moves by 0.30 (notebook 07, Section 5).

**Comparison across models.** Random forest's accuracy reacts most to the class mix; KNN's barely reacts.

**Possible explanations.**
- *Supported:* under label shift, accuracy = π·recall₁ + (1−π)·recall₀. Predicting accuracy at every rate from each seed's reference per-class recalls matches observed accuracy with a mean absolute error of 0.007, about the size of test-set noise (Figure 5). The models' sensitivity to the class mix equals the gap between their two recalls: small for KNN (0.769 vs 0.795), large for RF (0.732 vs 0.854).
- *Consistent with theory:* when p(x|y) is fixed, how well a model ranks positives above negatives should not change, which is what ROC-AUC shows (Lipton et al., 2018).
- *Supported:* probabilities calibrated at a 41% base rate are miscalibrated at other base rates — ECE is lowest at the training rate and rises in both directions (Figure 6A).

**What would test it further.** Correcting for the new base rate (e.g., re-weighting predicted probabilities with an estimated new prior, as in black-box shift estimation) and checking whether ECE and accuracy recover while ROC-AUC stays unchanged.

---

## Finding 3 — Calibration is the most fragile property under realistic shift

**Evidence.** ECE increases under natural shift for every model, all CIs above zero (LR +0.075, SVM +0.067, KNN +0.066, DT +0.045, RF +0.022), reaching 0.13–0.14 in Alabama and Florida for LR, SVM and KNN (Figure 6B). Under covariate shift, ECE changes little (at most about +0.027) and for several model–subgroup pairs the change is not distinguishable from zero.

**Comparison across models.** Random forest starts with the worst calibration (reference ECE 0.075 vs 0.014–0.035) but changes least under natural shift. Logistic regression starts best and changes most.

**Possible explanations.**
- *Consistent:* the states with the largest ECE increases are those whose share of high earners differs most from California's, mirroring Finding 2.
- *Speculative:* random forest's probabilities are already pulled toward the middle (a known property of averaging methods; Niculescu-Mizil & Caruana, 2005), which may leave less room for further miscalibration when the base rate falls. Not tested.

**Implication.** A model that keeps its accuracy or ranking under shift can still give probabilities that should not be trusted — relevant whenever probabilities are used for decisions, and consistent with Ovadia et al. (2019), who report this for deep learning.

---

## Finding 4 — Natural geographic shift causes consistent, moderate losses that go beyond label shift

**Evidence.** Balanced accuracy falls in all six states, all CIs below zero, from −0.017 (TX) to −0.039 (AL); ROC-AUC falls by 0.020–0.044 (notebook 07, Section 6; Figure 7). Across states, larger drops in the share of high earners go with larger losses (Spearman ρ = −0.94 for accuracy, −0.77 for balanced accuracy, −0.83 for ROC-AUC; six states).

**Comparison across models.** Differences between models are small (mean loss −0.020 to −0.027); only random forest vs KNN differs after correction (0.007).

**Possible explanations.**
- *Consistent:* label shift contributes — the pattern matches TableShift's report of a strong link between shift gaps and label shift (Gardner et al., 2023).
- *Supported that it is not only label shift:* pure label shift left ROC-AUC unchanged (Finding 2), whereas natural shift lowered it. So covariates and/or the relationship between features and income also differ between states.
- *Supported (characterization):* most of the apparent difference between states in the features comes from place of birth (domain-classifier AUC 0.90–0.96 with it, 0.57–0.63 without; Figure 11). The remaining covariate difference is modest.
- *Speculative:* the remaining ROC-AUC loss may reflect concept (Y|X) shift — for example, the same occupation and education paying differently in another state's labour market. WhyShift reports such shifts are common in tabular data (Liu et al., 2023), but this project did not isolate them.

**Limits.** Six states; state differences are confounded with each other; each state's share of high earners partly reflects its income levels, which also change p(y|x) relative to a fixed $50,000 threshold.

**What would test it.** Training a model on each target state and comparing its performance with the CA model's on the same data would separate the part of the gap that a model *could* recover (covariate/label) from the part it could not (concept shift).

---

## Finding 5 — Controlled shift did not reliably predict which model is most robust to natural shift

**Evidence.** The rank correlation between models' losses under controlled and natural shift is 0.30 for the controlled average, 0.90 for older-worker shift, 0.50 for low education and −0.10 for part-time; per seed it ranges from −0.50 to 0.70 (Figure 8). Random forest ranks 5th under part-time shift and 1st under natural shift.

**Interpretation, with limits.** Whether simulation "agrees" with reality depended on *which* subgroup was simulated. With five models these correlations are descriptive and cannot establish agreement or disagreement statistically; H5 is reported as not supported and inconclusive.

**Possible explanations.**
- *Consistent:* the simulations deliberately excluded concept shift, which may be part of natural shift (Finding 4); a simulation that omits a component of real shift cannot be expected to reproduce its effects.
- *Speculative:* older-worker shift may agree best because the age differences between states resemble it more than a population made entirely of part-time workers does. Not tested.

**Why this matters.** It echoes the concern behind WILDS (Koh et al., 2021) that artificial shifts may not represent real ones. In this project, conclusions about robustness drawn from one simulated scenario would not have carried over to real geographic shift.

---

## Finding 6 — Performance under shift largely follows in-distribution performance, and rankings are stable within the source domain

**Evidence.** Across models, in-distribution and shifted balanced accuracy are strongly correlated in every condition (r ≥ 0.92; natural shift 0.983–0.995; Figure 9). Within California, the ranking of models by accuracy was identical in all 10 seeds (notebook 04).

**Interpretation, with limits.** This matches "accuracy on the line" (Miller et al., 2021) and TableShift, but with five models it mostly reflects the gap between the stronger models (SVM, LR, RF) and the weaker ones (KNN, DT), and it does not mean every model loses the same amount: Findings 1 and 5 show that *how much* each loses depends on the shift.

---

## Finding 7 — Variability is part of reliability

**Evidence.** Averaged over all shifted conditions, the std across seeds of the change in balanced accuracy is lowest for logistic regression (0.011) and highest for the decision tree (0.016). At full covariate shift the decision tree's std reaches 0.063, versus at most 0.023 for the others. In notebook 04, the decision tree's variability came from the training data, not its own randomness (model-seed std 0).

**Possible explanations.** *Consistent:* single decision trees are known to be high-variance learners; small changes in the training sample change the splits. *Supported:* a single run would have misstated the decision tree's performance by up to about 2 points (range across seeds), and would have hidden the calibration difference between LR and SVM (notebook 04).

---

## Overall answer to the research question

On this dataset, distribution shift affected the five classical classifiers in ways that depended strongly on **the type of shift** and **the metric**:
- **Covariate shift** consistently lowered balanced accuracy, while accuracy could rise when the shift also changed the class balance.
- **Label shift** left ranking quality intact but changed accuracy in a predictable way and badly degraded calibration.
- **Natural geographic shift** caused moderate, consistent losses in balanced accuracy and ROC-AUC and large losses in calibration, more than label shift alone explains.
- **Reliability**, in the sense of trustworthy probabilities, degraded more than discrimination.
- **No single model was most robust across all shift types:** logistic regression lost least and was most stable under controlled covariate shift, while differences under natural shift were small, and controlled shift did not reliably predict the natural ranking.

---

## Limitations

1. **One dataset, one task, one year** (ACSIncome, CA 2018). Results may not generalize to other data, tasks or model families.
2. **Five classical models**, trained on a **10,000-row sample** for computational reasons; absolute performance with all training data may be higher.
3. **Light tuning** of one hyperparameter per model; for the decision tree and KNN the selected value lay at the edge of the grid.
4. **Fixed decision threshold** (0.5). Some accuracy changes are threshold effects and could be reduced by threshold adjustment.
5. **Controlled covariate shift changes one feature at a time** through subgroup selection; real shifts are multivariate.
6. **No simulated concept shift** (by design), and no temporal shift (variable coding changed between survey years).
7. **Natural shift uses six states**: too few for strong conclusions about what drives degradation; state characteristics are confounded.
8. **Unweighted data**: results describe the survey sample, not the population.
9. **Sex and race excluded** as model inputs; correlated proxies remain, and subgroup fairness was not analysed.
10. **Statistical power**: 10 seeds; correlations across five models are descriptive; "no evidence of a difference" does not mean no difference.
11. **Shift measurement** used a linear domain classifier, which detects only differences it can express.

## Further experiments

| Question raised | Experiment |
|---|---|
| Can label-shift damage be undone? | Estimate the new base rate (e.g., black-box shift estimation) and re-weight probabilities; check accuracy and ECE |
| Are accuracy gains/losses threshold effects? | Re-tune the threshold or recalibrate per condition; compare balanced accuracy |
| How much natural-shift loss is concept shift? | Train in-state models and compare with the CA model on the same data |
| Does controlled shift predict natural shift with more evidence? | Use all states (not six), to give H5 real statistical power |
| Does temporal shift behave differently? | Build validated crosswalks for occupation and relationship codes, then compare years |
| Do results hold for stronger tabular models and full data? | Add gradient boosting; train on the full training split; learning curves |
| Are the effects realistic for multivariate shift? | Shift several features together, e.g., by importance weighting towards another state's covariate distribution |

## References
See `docs/literature_review.md` for full references: Gardner et al. (2023), Koh et al. (2021), Lipton et al. (2018), Liu et al. (2023), Miller et al. (2021), Niculescu-Mizil & Caruana (2005), Ovadia et al. (2019).
