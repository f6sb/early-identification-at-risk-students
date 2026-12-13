# Early Identification of At-Risk Students Using Machine Learning: A Comparative Study of Random Forest and Neural Networks

**MSC 520 Artificial Intelligence — Individual Project**

Fahad Bin Sultan University, College of Computing

**Student:** Mohammad Someli
**Student ID:** 202614035
**Instructor:** Mohammad A. Mezher
**Degree:** Master
**Due date:** 15 December 2026

---

## Abstract

Identifying students likely to fail early enough to offer support is central to educational data mining, but easy to make artificially easy: earlier-period grades predict the final grade well while leaving little time to intervene. Can at-risk students instead be identified from demographic, family, school-related, and lifestyle information alone, before period grades are known? Using the Portuguese subset of the UCI Student Performance dataset (649 students), the task was formulated as binary classification, where a student is labelled at-risk if the final grade is below the pass mark of 10 out of 20 (15.4% of students). The first- and second-period grades were excluded to avoid near-target leakage. Three classifiers were compared under an identical, leakage-safe protocol: a Logistic Regression baseline, a Random Forest, and a multilayer perceptron (MLP) neural network. Hyperparameters and decision thresholds were selected by five-fold cross-validation on the training data only, and final performance was measured on a held-out test set. Random Forest performed best, achieving a cross-validated F1 score of 0.520 and, on the test set, an accuracy of 0.838, precision of 0.483, recall of 0.700, F1 of 0.571, and AUROC of 0.821, identifying 14 of the 20 at-risk test students. The MLP ranked students almost as well (AUROC 0.813) but converted fewer into correct positive predictions (recall 0.400, F1 0.410), while Logistic Regression reached F1 0.400 and AUROC 0.790. These differences require caution: with only 20 at-risk test students, bootstrap confidence intervals are wide and overlapping. Performance also degraded sharply when the models, fitted on Portuguese data, were applied unchanged to the Mathematics subset (AUROC 0.625–0.656), demonstrating weak transfer across subjects and contexts. Error, fairness, and importance analyses show the strongest predictors are associational, not causal; errors are uneven across groups; and some severely failing students are missed entirely. Removing 12 direct demographic, geographic, institutional, and family-background attributes preserved Random Forest cross-validated F1 (0.520 to 0.524) but reduced its test recall from 0.700 to 0.450 and did not uniformly improve subgroup error gaps, so fairness is not solved by deletion and retained proxies remain. Raw Random Forest probabilities also overstate absolute risk (mean predicted probability 0.327 against 0.154 prevalence; Brier score 0.137, expected calibration error 0.173), although training-only Platt recalibration improved both measures (Brier 0.109, ECE 0.055). Random Forest suits this small tabular dataset best, but real use would require local retraining, calibration, fairness monitoring, and accountable human review, offering support rather than labelling or punishing students.

**Keywords:** at-risk students; early warning; educational data mining; Random Forest; neural networks; logistic regression; class imbalance; data leakage; fairness; reproducibility

---

## 1. Introduction

### 1.1 Motivation

By the time a student has failed, low-cost, low-stigma support has largely passed. Likely strugglers must be identified early, while tutoring, mentoring, study-skills support, or a conversation about obstacles can still matter. Machine learning is attractive because the signals — prior failures, absences, study habits, family circumstances, aspirations, lifestyle — are numerous, interacting, and weakly predictive individually.

Student-performance prediction, however, contains a well-known trap. The strongest predictor of a final grade is often an earlier grade in the same course; a model using first- or second-period grades will look accurate, but much of that accuracy is late forecasting, not early warning. The UCI Student Performance dataset illustrates this: its documentation warns that the final grade `G3` is strongly correlated with the first- and second-period grades `G1` and `G2`, and that predicting `G3` without them is more difficult but "much more useful" (Cortez, 2008). This project excludes `G1` and `G2` entirely and asks what can be learned from background, school-related, and lifestyle information alone.

The intended use also shapes the formulation. A support team needs less a predicted grade, such as 9.4 out of 20, than a decision-relevant flag: does this student appear to need attention now? The task is therefore binary classification as at-risk or not at-risk, where at-risk means a final grade below the pass mark. This matches how early-alert systems are typically used and permits evaluation with minority-class metrics — precision, recall, and F1 — alongside ranking measures such as AUROC and AUPRC. The cost is lost granularity: students scoring 9 and 3 fall in the same category. This trade-off is discussed in Section 8.

### 1.2 Research questions

**RQ1.** How accurately can at-risk students (final grade `G3 < 10`) be identified from demographic, family, school-related, and lifestyle features, without using period grades `G1` or `G2`?

**RQ2.** Does a Random Forest or an MLP neural network outperform a Logistic Regression baseline on this small tabular dataset, and what explains any difference?

**RQ3.** Which factors drive the predictions, who does the selected model miss, and do its errors fall unevenly across student groups?

### 1.3 Success criteria

Success is not accuracy alone. Because only 15.4% of students in the primary dataset are at-risk, predicting "not at-risk" for everyone would already be correct for roughly five students in six while identifying nobody who needs help. The primary criteria are therefore recall and F1 for the at-risk class — how many at-risk students are found, and at what cost in false alarms — supported by precision, AUROC, and AUPRC. Success also requires rigour: an untouched test set, preprocessing fitted only within training folds, cross-validated thresholds, confidence intervals, and a reproducible pipeline — plus, given the ethical weight, an honest account of errors, subgroup differences, and limitations.

### 1.4 Approach and contributions

Three classifiers are compared under one protocol: Logistic Regression as an interpretable baseline, Random Forest as a tree-ensemble method, and an MLP as a neural-network method. The Portuguese subset (649 students) is used for training and testing; the Mathematics subset (395 students) is retained purely as external, domain-shift validation, with models fitted on Portuguese data applied unchanged to a different subject with much higher at-risk prevalence (32.9%). The contributions are: (i) a leakage-conscious formulation excluding period grades; (ii) a fair, identical-protocol comparison including threshold selection and uncertainty estimation; (iii) external validation exposing the limits of transfer; and (iv) error, fairness, sensitivity, calibration, and interpretability analyses with explicit ethical discussion.

Section 2 reviews related work. Section 3 describes the dataset and methodology, Section 4 the implementation, and Section 5 the experimental design. Section 6 presents results, Section 7 discusses them, Section 8 covers limitations, Section 9 ethical considerations, and Section 10 concludes. Appendices document reproducibility, hyperparameter grids, and declarations.

---

## 2. Related Work

### 2.1 Predicting student performance and early warning

Educational data mining (EDM) and learning analytics apply data-science methods to educational data to understand and support learning; Romero and Ventura (2020) survey the field, within which predicting performance and identifying at-risk students are established tasks. A systematic review of 162 studies found classification the most common approach, most studies predicting assessment, course, or programme performance or identifying students at risk of failing, and Random Forest and artificial neural networks among the five most popular algorithms (Alalawi et al., 2023). This supports both the classification formulation and the two principal comparators. The review also cautions that very few studies deployed remedial actions and evaluated their impact: predicting risk and proving an intervention improves outcomes are different claims, and this project makes only the first.

A risk model is only one component of a responsible system. Jayaprakash et al. (2014), describing the Open Academic Analytics Initiative, check portability across institutions and feed predictions into reporting and intervention. Two lessons apply despite their higher-education setting: output should trigger human follow-up, not act as a deterministic label; and models may not transport unchanged — tested here via the Mathematics validation.

Cortez and Silva (2008) modelled Mathematics and Portuguese achievement in two Portuguese secondary schools from grades and demographic, social, and school-related features. Comparing decision trees, Random Forest, neural networks, and support vector machines, with and without previous grades, they found accuracy depended substantially on period grades, with absences, parental job and education, and alcohol consumption also relevant. The UCI record makes the same point (Cortez, 2008). This project therefore works in the harder, early-identification regime and expects — and accepts — lower headline performance than grade-forecasting studies using `G1` and `G2`.

### 2.2 Model choice for small tabular data

Random Forest (Breiman, 2001) is an ensemble of randomised decision trees, each trained on a bootstrap sample with random feature selection at splits, combined by majority vote. Averaging decorrelated trees reduces variance relative to a single tree, and the method handles heterogeneous tabular features, non-linear relationships, and interactions without feature scaling — properties suited to a few hundred students described by ordinal, nominal, and numeric variables.

Grinsztajn et al. (2022) benchmarked tree-based models against deep-learning models, including MLPs, on 45 tabular datasets with extensive hyperparameter search, finding tree-based models still state of the art on medium-sized data of roughly ten thousand samples, attributed to inductive biases such as robustness to uninformative features and learning irregular functions. At 649 students, this dataset is far smaller, so the finding motivates a hypothesis — Random Forest will be competitive with or better than the MLP — rather than proving the outcome. Both models must receive a fair tuning budget.

A serious comparison also needs a serious baseline. Systematic evidence from clinical prediction modelling shows machine learning does not automatically outperform logistic regression under fair, low-bias comparison (Christodoulou et al., 2019); although from medicine, the methodological point transfers. Rudin (2019) similarly argues interpretable models should not be displaced by black-box models with post-hoc explanations for consequential decisions unless the predictive gain is real and worthwhile. Logistic Regression is therefore the reference against which additional complexity must justify itself.

### 2.3 Evaluation under class imbalance

At-risk students are a minority class, shaping training and evaluation. He and Garcia (2009) explain why majority-biased learners can perform poorly on the minority class while appearing successful overall; remedies include sampling, cost-sensitive learning, and threshold adjustment, with evaluation focused on minority-class performance. This project uses balanced class weights and treats the threshold as a design choice selected by cross-validation, reflecting the asymmetric costs of missing an at-risk student versus a false alarm. It deliberately avoids synthetic oversampling such as SMOTE, to avoid inventing synthetic students and complicating interpretation; that choice is examined as a limitation.

Metric choice matters as much as training. Saito and Rehmsmeier (2015) show ROC analysis can look deceptively favourable under imbalance, because the false-positive rate is diluted by many true negatives, whereas precision–recall analysis reflects the fraction of positive predictions that are correct. Accordingly, AUPRC is reported alongside AUROC, with at-risk prevalence (0.154) stated next to AUPRC values, since a random classifier's AUPRC equals the prevalence. Accuracy is reported for completeness but never interpreted alone.

### 2.4 Leakage, reproducibility, and explainability

Kaufman et al. (2012) formalise leakage as introducing target information not legitimately available at prediction time, arguing for strict separation between learning and prediction. Excluding `G1` and `G2` applies this principle, as does fitting imputation, encoding, and scaling only on training folds, since fitting preprocessing on the full dataset leaks test distributional information into training. Kapoor and Narayanan (2023) document leakage as a widespread cause of overoptimistic, non-reproducible results and recommend explicit documentation of clean train–test separation. Fixed seeds, stratified splitting, cross-validated thresholds, pinned versions, and recorded data hashes are validity requirements in that spirit, not cosmetic extras.

Permutation importance measures how much the fitted model's performance depends on each feature. Fisher et al. (2019) emphasise that it describes the reliance of a particular model — or a class of similarly accurate models — and can differ between equally good models. It evidences model reliance, not causes of failure: a feature may proxy for context or resources without being an intervention lever.

### 2.5 Fairness and ethics of at-risk prediction

Aggregate metrics cannot answer fairness questions. Gardner et al. (2019) propose slicing analysis — evaluating performance separately across subgroups — because aggregate performance can conceal differential accuracy; in their large-scale study, fairness varied by algorithm and feature set. Slicing by sex, address type, and parental education is adopted here, with far smaller subgroups and correspondingly uncertain estimates. Baker and Hawn (2022) show bias can enter at every pipeline stage: variable definitions, dataset composition, feature construction, model development, and deployment. Variables such as parental education, family support, school attended, or address type may proxy for socioeconomic disadvantage, and removing a protected attribute such as sex does not guarantee fairness, because other variables can reconstruct it.

Two ethical constraints follow. Slade and Prinsloo (2013) analyse consent, privacy, de-identification, surveillance, and power in learning analytics, arguing a student's performance and identity are temporal and context-dependent; an "at-risk" prediction is a temporary signal, not a permanent label. Prinsloo and Slade (2017) argue identifying students who may need help creates an obligation to act: accountable human review, privacy protection, and resourced, effective interventions. A prediction triggering no support, or punishment, fails ethically even if accurate. These positions shape Section 9 and the recommendations.

---

## 3. Dataset and Methodology

### 3.1 Dataset

The project uses the Student Performance dataset from the UCI Machine Learning Repository (Cortez, 2008), originally studied by Cortez and Silva (2008). It describes secondary-school students in two Portuguese schools, with demographic, family, school-related, lifestyle, and grade attributes from school reports and questionnaires, distributed under a Creative Commons Attribution 4.0 licence (CC BY 4.0) with DOI 10.24432/C5TG7T. Raw data are not redistributed in the repository, which documents the source and provides a download script (Appendix A).

The **Portuguese subset** (649 students) is used for training, tuning, and testing. The **Mathematics subset** (395 students) is external validation only: Portuguese-fitted models are applied unchanged. Differing in subject and prevalence — 32.9% at-risk versus 15.4% — it is a genuine domain-shift test, never used for training, tuning, thresholds, or model selection, and reported separately so weak transfer cannot hide in pooled metrics.

### 3.2 Target definition and feature set

The target is binary: `at_risk = 1` if the final grade `G3 < 10`, and `0` otherwise, where 10 out of 20 is the Portuguese pass mark. In the Portuguese subset, 100 of 649 students (15.4%) are at-risk. The threshold is educationally meaningful but a simplification: scoring 9 is treated like scoring 2, and 10 like 19 (Section 8).

The 30 features comprise 13 numeric or ordinal variables (age, mother's and father's education, travel time, weekly study time, past class failures, quality of family relationships, free time, going out with friends, weekday and weekend alcohol consumption, health status, and absences) and 17 nominal categorical variables (school, sex, urban/rural address, family size, parents' cohabitation status, mother's and father's jobs, reason for choosing the school, guardian type, extra educational support, family educational support, extra paid classes, extracurricular activities, nursery attendance, desire for higher education, internet access at home, and romantic relationship). `G1` and `G2` are excluded in all experiments: including them would convert early warning into late grade forecasting with near-target leakage (Cortez, 2008; Kaufman et al., 2012). The resulting lower achievable performance is accepted as the cost of a useful prediction horizon.

### 3.3 Preprocessing

All preprocessing sits inside scikit-learn Pipelines, so every transformation is fitted on training data only and re-fitted within each cross-validation fold. Numeric and ordinal features are imputed with the training-fold median; ordinal variables such as parental education retain ordered values, preserving ranking information. Nominal features are imputed with the training-fold mode and one-hot encoded, with unseen categories at prediction time ignored. Standard scaling is applied only for Logistic Regression and the MLP, whose optimisation depends on feature scale; Random Forest receives unscaled values, since tree splits are scale-invariant. No feature selection occurs outside the pipelines, and no test-set statistic influences training.

### 3.4 Models

**Logistic Regression (baseline).** A linear model of the log-odds of being at-risk; coefficients indicate each feature's direction and relative association. It is fast, interpretable, and a credible competitor rather than a formality (Christodoulou et al., 2019; Rudin, 2019). Regularisation strength is tuned by cross-validation.

**Random Forest.** An ensemble of randomised decision trees combined by majority vote (Breiman, 2001), capturing non-linear effects and interactions and robust to uninformative features and mixed types. Tuned hyperparameters are number of trees, maximum depth, and minimum samples per leaf, the latter two controlling the bias–variance trade-off.

**MLP neural network.** A feed-forward multilayer perceptron with a single hidden layer, trained by backpropagation with L2 regularisation; hidden-layer size, regularisation strength (`alpha`), and initial learning rate are tuned. It is the most flexible and most data-hungry model; with 519 training students, capacity must be constrained to avoid memorisation.

Imbalance is handled identically in spirit: balanced class weights, so minority-class errors count more heavily (He & Garcia, 2009). Logistic Regression and Random Forest accept `class_weight` directly; scikit-learn's `MLPClassifier` does not, so a small wrapper computes balanced sample weights from each training fold's labels and passes them to the MLP. No synthetic oversampling (such as SMOTE) is used (Section 2.3).

Two deviations are documented for transparency. First, Logistic Regression regularisation is tuned over `alpha` rather than `C`, because scikit-learn version 1.10 deprecates `C` in favour of `alpha = 1/C`; the grid `alpha ∈ {0.1, 1, 10, 100}` is exactly equivalent to `C ∈ {10, 1, 0.1, 0.01}`. Second, the MLP uses no early stopping: its internal validation split is tiny and imbalanced at this sample size and halted training almost immediately in initial experiments, so regularisation with cross-validated hidden-layer selection is used instead.

### 3.5 Decision thresholds

A probabilistic classifier becomes an early-warning system only when a threshold converts probabilities into flags. The conventional 0.5 is arbitrary under imbalance and asymmetric costs: missing an at-risk student is generally more costly than a false alarm leading to a benign offer of support. The threshold is therefore selected to maximise at-risk F1 on out-of-fold probabilities from cross-validation within the training set, then applied unchanged to the test set. Default-0.5 results are always reported alongside, so threshold tuning's effect is visible. As Section 6 shows, this matters: tuning helped two models on the test set and hurt the third — with few positive cases, threshold effects are noisy.

---

## 4. Implementation

The implementation is original Python code, organised as a small package under `src/`, built on the public scikit-learn, pandas, NumPy, and Matplotlib libraries. No external code was copied and no pretrained models are used. Modules separate concerns: `config.py` holds paths, the random seed, and the target definition; `data.py` alone knows the raw column layout, defines feature lists, constructs the label, and enforces the exclusion of `G1` and `G2`; `download_data.py` fetches data from the official UCI source; `models.py` builds pipelines, classifiers, the balanced-weight MLP wrapper, and grids; `evaluate.py` computes metrics, bootstrap intervals, fairness slices, permutation importance, and error profiles; and `train.py` runs the experiment and writes results to `results/`. A small test module checks leakage controls and threshold logic without requiring the data.

Every number was generated by running the committed code, which writes the tables, figures, summary, and metadata (versions, seed, sizes, at-risk rates, SHA-256 data hashes). The environment is pinned in `requirements.txt` (Python 3.12.3, scikit-learn 1.10.0, pandas 3.1.2, NumPy 2.5.5, Matplotlib 3.11.2), the seed is fixed at 42, and a full run of the full-feature and sensitivity suites takes roughly five to six minutes on a laptop-class CPU. Appendix A gives exact commands. Generative-AI assistance is declared in Appendix C; all outputs were verified by executing the code and checking the artefacts.

---

## 5. Experimental Design

The Portuguese subset is split once, stratified by label, into 519 training and 130 held-out test students, of whom 20 are at-risk, preserving the 15.4% prevalence in both parts. The test set is never used for tuning, threshold selection, or model selection; the headline model is chosen by cross-validated training performance, before test results are examined.

Within training, five-fold stratified cross-validation serves two purposes. Grid search selects hyperparameters optimising at-risk F1, with deliberately small grids — four values for Logistic Regression, eighteen combinations each for Random Forest and the MLP (Appendix B) — because a large search over 519 students would overfit the folds. Out-of-fold probabilities from the tuned models then select each threshold (Section 3.5). Cross-validated F1 and AUROC are reported as means with standard deviations, so fold-to-fold instability is visible.

Test evaluation reports accuracy, at-risk precision, recall, and F1 at both thresholds, AUROC, AUPRC, and confusion matrices, with bootstrap 95% confidence intervals (2,000 resamples) for F1 and AUROC. The selected model is examined through permutation importance, an error profile (true positives, false negatives, false positives, true negatives), and fairness slices by sex, address type, and parental education (Gardner et al., 2019), with subgroup sizes beside every metric. External validation applies the Portuguese-fitted models and thresholds to the full Mathematics subset. Two further analyses complete the design. The sensitivity analysis (Section 6.6) reruns the identical split, cross-validation, grids, weighting, pipelines, and out-of-fold threshold selection after excluding 12 direct demographic, geographic, institutional, and family-background attributes, so that only the feature set changes; sensitive attributes are then used solely to audit subgroup errors. The calibration analysis (Section 6.7) assesses full-feature probabilities on the held-out test set using Brier score, expected calibration error (ECE) over five equal-width bins, and reliability diagrams; an exploratory Platt recalibrator is fitted only on out-of-fold training probabilities and applied to the test set, never fitted or selected using test labels.

---

## 6. Results

### 6.1 Cross-validation and model selection

Table 1 summarises cross-validation. Random Forest achieved the highest mean CV F1 (0.520) and AUROC (0.839) and was selected as the headline model for error and fairness analysis. Logistic Regression was close on F1 (0.508) with lower AUROC (0.804); the MLP trailed on both (F1 0.479, AUROC 0.797). Standard deviations are substantial relative to the differences — Random Forest CV F1 SD is 0.116 — so the ranking is indicative, not decisive. Selected hyperparameters favour constrained models: 500 trees limited to depth 5 with at least 5 samples per leaf, a small MLP with 16 hidden units and strong regularisation (`alpha = 1.0`), and heavily regularised logistic regression (`alpha = 100`). On 519 training students, capacity control matters more than capacity.

**Table 1.** Cross-validation on the training set (5-fold stratified, mean ± SD) and CV-tuned decision thresholds. Out-of-fold (OOF) F1 is computed on pooled out-of-fold probabilities.

| Model | Best hyperparameters | CV F1 | CV AUROC | Tuned threshold | OOF F1 (tuned) | OOF F1 (0.5) |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | alpha = 100 | 0.508 ± 0.073 | 0.804 ± 0.065 | 0.51 | 0.509 | 0.507 |
| **Random Forest** | 500 trees, depth 5, min. leaf 5 | **0.520 ± 0.116** | **0.839 ± 0.052** | 0.47 | 0.531 | 0.519 |
| MLP Neural Network | hidden (16,), alpha = 1.0, lr = 0.001 | 0.479 ± 0.101 | 0.797 ± 0.065 | 0.43 | 0.491 | 0.472 |

### 6.2 Held-out test performance

Table 2 reports the held-out test set (130 students, 20 at-risk). At its CV-tuned threshold of 0.47, Random Forest was best on every at-risk-focused metric: accuracy 0.838, precision 0.483, recall 0.700, F1 0.571, AUROC 0.821, and AUPRC 0.416 against a prevalence baseline of 0.154. It identified 14 of 20 at-risk students, missed 6, and raised 15 false alarms among 110 not-at-risk students — roughly one false alarm per true identification. Acceptability depends on support capacity: an institutional, not statistical, judgement.

The MLP contrasts instructively: AUROC 0.813 is close to Random Forest's 0.821, indicating comparable ranking, but recall is only 0.400 and F1 0.410 — it converts ranking into correct positive calls far less effectively. Logistic Regression is weakest on the test set at its tuned threshold (precision 0.360, recall 0.450, F1 0.400, AUROC 0.790) despite competitive cross-validation, illustrating small-sample ranking instability.

Threshold tuning also deserves scrutiny. Moving from 0.5 to the CV-tuned threshold improved test F1 for Random Forest (0.545 to 0.571) and substantially for the MLP (0.324 to 0.410), but worsened Logistic Regression (0.480 to 0.400). Because thresholds were selected without touching the test set, this mixed outcome is honest evidence about the method: with 20 positive cases, moving two or three students across the boundary changes F1 markedly. Bootstrap 95% intervals confirm the uncertainty: F1 [0.207, 0.556] for Logistic Regression, [0.378, 0.730] for Random Forest, and [0.200, 0.604] for the MLP; AUROC [0.685, 0.883], [0.709, 0.917], and [0.706, 0.908] respectively. They overlap heavily. Random Forest performed best here and was selected by a pre-registered criterion; it is not proven superior in general.

**Table 2.** Held-out test performance (Portuguese subset, 130 students, 20 at-risk). Precision, recall, and F1 refer to the at-risk class. Bootstrap 95% CIs (2,000 resamples) are shown for the CV-tuned threshold.

| Model | Threshold | Accuracy | Precision | Recall | F1 | AUROC | AUPRC | TP | FN | FP | TN | F1 95% CI | AUROC 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.51 (CV) | 0.792 | 0.360 | 0.450 | 0.400 | 0.790 | 0.353 | 9 | 11 | 16 | 94 | [0.207, 0.556] | [0.685, 0.883] |
| Logistic Regression | 0.50 | 0.800 | 0.400 | 0.600 | 0.480 | 0.790 | 0.353 | 12 | 8 | 18 | 92 | — | — |
| **Random Forest** | 0.47 (CV) | **0.838** | **0.483** | **0.700** | **0.571** | **0.821** | **0.416** | 14 | 6 | 15 | 95 | [0.378, 0.730] | [0.709, 0.917] |
| Random Forest | 0.50 | 0.846 | 0.500 | 0.600 | 0.545 | 0.821 | 0.416 | 12 | 8 | 12 | 98 | — | — |
| MLP Neural Network | 0.43 (CV) | 0.823 | 0.421 | 0.400 | 0.410 | 0.813 | 0.380 | 8 | 12 | 11 | 99 | [0.200, 0.604] | [0.706, 0.908] |
| MLP Neural Network | 0.50 | 0.808 | 0.353 | 0.300 | 0.324 | 0.813 | 0.380 | 6 | 14 | 11 | 99 | — | — |

![Figure 1. ROC and precision–recall curves for the three models on the held-out test set. The precision–recall panel should be read against the at-risk prevalence baseline of 0.154.](../results/figures/roc_pr_curves.png)

![Figure 2. Confusion matrices at each model's CV-tuned threshold. Random Forest identifies 14 of 20 at-risk students with 15 false alarms.](../results/figures/confusion_matrices.png)

![Figure 3. Comparison of cross-validated and test performance across the three models, showing the agreement in ranking and the width of fold-to-fold variation.](../results/figures/model_comparison.png)

### 6.3 External validation under domain shift

Table 3 applies the Portuguese-fitted models unchanged to Mathematics (395 students, 32.9% at-risk). All degrade sharply: AUROC falls to 0.656 for Logistic Regression, 0.625 for Random Forest, and 0.626 for the MLP. At the tuned thresholds, F1 is 0.464 for the baseline, 0.448 for the MLP, and only 0.322 for Random Forest, whose recall collapses to 0.223 — just 29 of 130 at-risk Mathematics students identified. The best model within its home distribution is the worst traveller; the linear baseline degrades most gracefully.

This is retained deliberately. Subject, prevalence (32.9% versus 15.4%), and presumably background–outcome relationships differ; a threshold tuned at 15.4% is miscalibrated at 32.9% before feature effects change. As Jayaprakash et al. (2014) warn, models do not transport unchanged: deployment elsewhere requires local retraining, threshold re-selection, and revalidation. Reporting the degradation evidences rigour more than a within-distribution score alone.

**Table 3.** External validation on the Mathematics subset (395 students, 130 at-risk). Models fitted and thresholds tuned on Portuguese training data only.

| Model | Threshold | Accuracy | Precision | Recall | F1 | AUROC | AUPRC | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.51 (CV) | 0.714 | 0.605 | 0.377 | 0.464 | 0.656 | 0.546 | 49 | 81 | 32 | 233 |
| Random Forest | 0.47 (CV) | 0.691 | 0.580 | 0.223 | 0.322 | 0.625 | 0.518 | 29 | 101 | 21 | 244 |
| MLP Neural Network | 0.43 (CV) | 0.732 | 0.694 | 0.331 | 0.448 | 0.626 | 0.521 | 43 | 87 | 19 | 246 |

### 6.4 Feature importance and error profile

Permutation importance for Random Forest (drop in test F1 when each feature is shuffled) is dominated by `school` (0.161) and `higher`, whether the student wants higher education (0.157), followed by `guardian` (0.053) and past class `failures` (0.042), with family-relationship quality, weekend alcohol consumption, nursery attendance, reason for choosing the school, family support, and address type contributing smaller amounts. Following Fisher et al. (2019), these describe model reliance, not causal effects. With only two schools, `school` may encode institutional, intake, or socioeconomic-composition differences rather than anything about an individual, risking different treatment because of where a student studies. `higher` plausibly proxies motivation, expectations, and family resources, not a lever that can be switched on. Past failures, by contrast, is an educationally intelligible academic-history signal.

The error profile shows who is missed. The 6 false negatives had a mean final grade of 4.33 — severely failing, not borderline — yet averaged fewer absences (3.33) than correctly identified at-risk students (5.57) and similar study time, so the visible behavioural signals were largely absent. False positives (15 students) averaged 11.80, just above the pass mark, with more past failures (0.53) than true negatives (0.03); many were plausibly struggling but passed. True positives averaged 7.07, with the highest absences and oldest mean age (17.57 years). A background-and-lifestyle model will miss some students in greatest difficulty precisely because it is invisible in those variables — it must not be the sole route to support.

![Figure 4. Permutation importance for the Random Forest (drop in test F1). Importance indicates model reliance, not causation (Fisher et al., 2019).](../results/figures/permutation_importance.png)

### 6.5 Fairness slices

Table 4 reports Random Forest performance across test subgroups (Gardner et al., 2019). Recall is 0.800 for female and 0.600 for male students. The false-positive rate is 0.333 for rural versus 0.081 for urban students — rural not-at-risk students are flagged at roughly four times the urban rate, while rural at-risk prevalence is also higher (0.273 versus 0.113). Most strikingly, recall is 0.286 for students whose parents have higher education (level 3 or above) against 0.923 for lower parental education: the model almost always finds at-risk students from less-educated families and usually misses those from more-educated families. Plausibly, family-background proxies raise predicted risk for one group and lower it for the other, so a student whose background "looks safe" is overlooked — consistent with the false-negative profile and Baker and Hawn's (2022) account of proxy bias.

These numbers must not be over-interpreted: the rural slice has 33 students and the higher-parental-education slice only 7 at-risk students, so two students would move its recall by roughly 0.29. The slices prompt scrutiny and larger-sample monitoring, not proof of unfairness. But aggregate performance clearly conceals subgroup variation large enough to matter for allocating support, and subgroup sizes must accompany subgroup metrics.

**Table 4.** Fairness slices for the Random Forest at its CV-tuned threshold (test set). Small subgroups: interpret cautiously.

| Slice | Group | n | At-risk prevalence | Predicted at-risk rate | Recall | False-positive rate | Precision |
|---|---|---|---|---|---|---|---|
| Sex | Female | 80 | 0.125 | 0.200 | 0.800 | 0.114 | 0.500 |
| Sex | Male | 50 | 0.200 | 0.260 | 0.600 | 0.175 | 0.462 |
| Address | Rural | 33 | 0.273 | 0.424 | 0.667 | 0.333 | 0.429 |
| Address | Urban | 97 | 0.113 | 0.155 | 0.727 | 0.081 | 0.533 |
| Parental education | Higher (≥ 3) | 69 | 0.101 | 0.087 | 0.286 | 0.065 | 0.333 |
| Parental education | Lower (< 3) | 61 | 0.213 | 0.377 | 0.923 | 0.229 | 0.522 |

### 6.6 Sensitivity analysis: excluding sensitive and proxy attributes

The full-feature model relies heavily on `school` and on demographic, geographic, institutional, and family-background variables a support team cannot act on and that may encode socioeconomic status. A sensitivity analysis therefore re-runs the identical protocol — same split, cross-validation, grids, and threshold selection — after removing age, school, sex, address, family size, parents' cohabitation status, mother's and father's education, mother's and father's jobs, guardian type, and reason for choosing the school. Retained variables mainly describe school experience, support, behaviour, aspiration, and lifestyle. The aim is to measure how much performance depends on direct background attributes and how subgroup errors change without them. Two cautions apply regardless of outcome: removal does not make the model proxy-free, since paid classes, internet access, nursery attendance, family support, travel time, and desire for higher education can still correlate with socioeconomic circumstances (Baker & Hawn, 2022); and equal performance would not prove fairness, nor worse performance justify retaining sensitive attributes. The analysis informs a trade-off judgement rather than settling it.

Table 5 compares the full-feature and sensitivity suites. The headline pattern is mixed in cross-validation and clearly negative for ranking and recall on the held-out test set. Sensitivity Random Forest, again selected within its suite by CV F1, preserved mean CV F1 (0.520 to 0.524) and the MLP improved slightly (0.479 to 0.494), while Logistic Regression fell (0.508 to 0.469). Mean CV AUROC, however, fell for every model: Logistic Regression 0.804 to 0.756, Random Forest 0.839 to 0.750, and MLP 0.797 to 0.744. The excluded background attributes therefore carry substantial ranking signal even where thresholded CV F1 appears preserved.

On the test set, sensitivity Random Forest accuracy was almost unchanged (0.838 to 0.831) and AUPRC was essentially identical (0.416 to 0.415), but precision fell from 0.483 to 0.450, recall fell sharply from 0.700 to 0.450, F1 fell from 0.571 to 0.450, and AUROC fell from 0.821 to 0.731. In student counts, it caught 9 rather than 14 of the 20 at-risk students, with 11 rather than 15 false alarms. Logistic Regression test F1 fell from 0.400 to 0.360 with recall unchanged at 0.450, and MLP test F1 fell slightly from 0.410 to 0.400 with recall unchanged at 0.400; their AUROC values fell by 0.098 and 0.136 respectively. Sensitivity bootstrap intervals remain wide — for example, Random Forest F1 [0.227, 0.632] and AUROC [0.590, 0.861] — so individual deltas are uncertain, but the consistent AUROC decline across all three models is the more robust signal.

**Table 5.** Full-feature versus sensitivity performance. Sensitivity excludes age, school, sex, address, family size, parents' cohabitation status, mother's and father's education and jobs, guardian type, and reason for choosing the school (12 attributes; 18 retained). Test metrics use each suite's CV-tuned threshold; all sensitivity thresholds were 0.50.

| Model | CV F1 full → sensitivity | CV AUROC full → sensitivity | Test precision full → sensitivity | Test recall full → sensitivity | Test F1 full → sensitivity | Test AUROC full → sensitivity | Test AUPRC full → sensitivity |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.508 → 0.469 | 0.804 → 0.756 | 0.360 → 0.300 | 0.450 → 0.450 | 0.400 → 0.360 | 0.790 → 0.692 | 0.353 → 0.291 |
| **Random Forest** | 0.520 → 0.524 | 0.839 → 0.750 | 0.483 → 0.450 | 0.700 → 0.450 | 0.571 → 0.450 | 0.821 → 0.731 | 0.416 → 0.415 |
| MLP Neural Network | 0.479 → 0.494 | 0.797 → 0.744 | 0.421 → 0.400 | 0.400 → 0.400 | 0.410 → 0.400 | 0.813 → 0.677 | 0.380 → 0.320 |

Fairness slices for sensitivity Random Forest (Table 6) do not show uniform improvement. The sex recall gap narrowed (full: female 0.800, male 0.600; sensitivity: female 0.400, male 0.500) and the parental-education recall gap narrowed (full: higher 0.286, lower 0.923; sensitivity: higher 0.286, lower 0.538), but partly because overall recall fell — levelling down is not an equity achievement. The address recall gap widened (full: rural 0.667, urban 0.727; sensitivity: rural 0.333, urban 0.545), and false-positive-rate gaps remained material, including rural 0.208 versus urban 0.070 and lower parental education 0.188 versus higher 0.032. With 130 test students and only 20 at-risk cases, each subgroup estimate is noisy; the defensible conclusion is that deleting direct background attributes changes who is missed, reduces ranking quality and at-risk recall, and leaves proxy leakage through retained variables such as paid classes, internet access, nursery attendance, family support, travel time, and desire for higher education. Fairness is not solved by attribute deletion, and any deployment decision must weigh the support lost when recall falls against the governance benefits of not using direct background attributes, with subgroup monitoring either way (Baker & Hawn, 2022; Gardner et al., 2019).

**Table 6.** Fairness slices for sensitivity Random Forest at its CV-tuned threshold of 0.50 (test set). Sensitive attributes were used only to audit errors, not as model inputs. Small subgroups: interpret cautiously.

| Slice | Group | n | At-risk prevalence | Predicted at-risk rate | Recall | False-positive rate | Precision |
|---|---|---|---|---|---|---|---|
| Sex | Female | 80 | 0.125 | 0.100 | 0.400 | 0.057 | 0.500 |
| Sex | Male | 50 | 0.200 | 0.240 | 0.500 | 0.175 | 0.417 |
| Address | Rural | 33 | 0.273 | 0.242 | 0.333 | 0.208 | 0.375 |
| Address | Urban | 97 | 0.113 | 0.124 | 0.545 | 0.070 | 0.500 |
| Parental education | Higher (≥ 3) | 69 | 0.101 | 0.058 | 0.286 | 0.032 | 0.500 |
| Parental education | Lower (< 3) | 61 | 0.213 | 0.262 | 0.538 | 0.188 | 0.438 |

![Figure 5. Full-feature versus sensitivity performance by model. Cross-validated F1 is broadly preserved for Random Forest and the MLP, but AUROC and Random Forest test recall fall when direct background attributes are excluded.](../results/figures/sensitivity_comparison.png)

### 6.7 Calibration analysis

Discrimination metrics such as AUROC measure ranking, but a system reporting risk probabilities needs them to mean what they say: among students assigned 40% risk, roughly 40% should be at-risk. Calibration is therefore examined via reliability diagrams, Brier scores, and expected calibration error for the three full-feature models on the test set, with binning documented. It is assessed, not repaired, on the test set; any recalibration must be fitted within cross-validation on training data to avoid leakage (Kaufman et al., 2012). The Mathematics validation already suggests probabilities and thresholds tuned at 15.4% prevalence will be miscalibrated at 32.9%, so results bear directly on whether probabilities could support triage or only ranking.

Calibration was assessed on the 130-student held-out test set (observed at-risk prevalence 0.154) using Brier score, expected calibration error (ECE), mean predicted probability, and reliability diagrams with five equal-width bins on [0, 1]: [0, 0.2), [0.2, 0.4), [0.4, 0.6), [0.6, 0.8), and [0.8, 1.0]. ECE is the count-weighted mean absolute gap between mean predicted probability and observed at-risk rate across bins. Five bins are a compromise for a test set with only 20 at-risk students; bin counts are reported in the generated outputs so unstable bins remain visible. A constant reference assigning every student the training prevalence (0.154) has Brier score 0.130 and ECE 0.000 by construction on this test set; it is a calibration reference, not a triage model, because it ranks nobody.

Table 7 shows that raw probabilities from the balanced-weight models overstate absolute risk, most strongly for Logistic Regression and Random Forest. Raw Random Forest mean predicted probability was 0.327 — more than double the observed prevalence of 0.154 — with Brier score 0.137 and ECE 0.173. Raw Logistic Regression was worse still (mean probability 0.392, Brier 0.172, ECE 0.239). This inflation is an expected side effect of balanced class weighting, which improves minority-class detection while shifting the probability scale upward. Consequently, raw scores from these models are suitable for ranking and threshold-based referral, but must not be quoted to staff or students as literal individual risk percentages: a raw Random Forest score of 0.47, the operating threshold, does not mean a 47% observed chance of being at-risk. The raw MLP was closest to calibrated overall (mean probability 0.198, Brier 0.126, ECE 0.064), but its highest bin is unstable — only 6 students, mean predicted probability 0.906, observed at-risk rate 0.167 — so its apparently good aggregate calibration should not be over-trusted, especially for the highest-risk students where decisions matter most.

An exploratory Platt (sigmoid) recalibrator, fitted only on out-of-fold training probabilities and then applied unchanged to the test set, improved calibration for Logistic Regression and Random Forest without changing their ranking (AUROC unchanged). Recalibrated Random Forest mean probability was 0.156, close to the 0.154 prevalence, with Brier score improving from 0.137 to 0.109 and ECE from 0.173 to 0.055. Recalibrated Logistic Regression reached Brier 0.120 and ECE 0.041. The same procedure worsened the MLP (Brier 0.126 to 0.128; ECE 0.064 to 0.099), showing that recalibration is model-specific and must itself be validated. Recalibration also does not preserve the classification operating point automatically: a threshold chosen on raw probabilities must be re-derived on recalibrated out-of-fold probabilities before any deployment. The defensible conclusion is that training-only recalibration is a promising and probably necessary deployment step for the headline Random Forest, subject to representative local validation and subgroup calibration monitoring; this small test set cannot establish stable calibration on its own.

**Table 7.** Calibration on the held-out test set (130 students, observed prevalence 0.154; five equal-width bins). Platt recalibration was fitted only on out-of-fold training probabilities.

| Model | Variant | Mean predicted probability | Brier score | ECE | AUROC |
|---|---|---|---|---|---|
| Prevalence-only reference | Constant 0.154 | 0.154 | 0.130 | 0.000 | — |
| Logistic Regression | Raw | 0.392 | 0.172 | 0.239 | 0.790 |
| Logistic Regression | Platt recalibrated | 0.135 | 0.120 | 0.041 | 0.790 |
| **Random Forest** | Raw | 0.327 | 0.137 | 0.173 | 0.821 |
| **Random Forest** | Platt recalibrated | 0.156 | 0.109 | 0.055 | 0.821 |
| MLP Neural Network | Raw | 0.198 | 0.126 | 0.064 | 0.813 |
| MLP Neural Network | Platt recalibrated | 0.099 | 0.128 | 0.099 | 0.813 |

![Figure 6. Reliability diagrams for raw and training-only Platt-recalibrated probabilities. Points below the diagonal indicate overstatement of absolute risk; bin sizes are small at high predicted probabilities.](../results/figures/calibration_reliability.png)


---

## 7. Discussion

For **RQ1**, at-risk students can be identified from background, school-related, and lifestyle information with moderate success: AUROC 0.821, and at a cross-validated threshold 70% of at-risk students found at precision 0.483. That is far better than chance and far from reliable individual prediction — the expected regime for the no-period-grades task Cortez and Silva (2008) and the UCI documentation describe. Signal exists before grades are known, but it is diffuse, partly proxy-based, and cannot determine an individual's outcome.

For **RQ2**, Random Forest was best on both cross-validation and test criteria, the MLP ranked nearly as well but decided more weakly at its threshold, and Logistic Regression was competitive in cross-validation but weakest on the test set. The dataset is small (649 students, 100 at-risk), heterogeneous, and tabular, with plausibly non-linear, interacting effects — conditions favouring tree ensembles' inductive biases while neural networks remain data-hungry (Grinsztajn et al., 2022). The selected hyperparameters agree: a shallow, regularised forest and a small, strongly weight-decayed MLP both signal that variance control dominates. Balanced class weighting was essential for the MLP in particular; without it, minority recall collapses. Yet overlapping bootstrap intervals and the baseline's cross-validation competitiveness counsel against triumphalism: under this protocol, on this dataset, Random Forest was best of the three, plausibly rather than provenly. The baseline also vindicates its inclusion (Christodoulou et al., 2019): comparing only the headline algorithms could not have shown how much a transparent linear model already achieves, nor how gracefully it degrades under shift.

External validation may be the most consequential finding: Random Forest recall fell to 0.223 on Mathematics. Prevalence shift explains part, but AUROC also fell substantially, so ranking itself does not transfer. An early-warning model is a local instrument — trained, thresholded, calibrated, and fairness-checked on its population, revalidated when it changes (Jayaprakash et al., 2014). Within-distribution scores overstate performance elsewhere.

For **RQ3**, reliance on `school` and `higher`, the subgroup differences in Table 4, and the false-negative profile tell a coherent, cautionary story. Much signal is contextual and aspirational rather than behavioural; students whose backgrounds look protective can be missed even when failing severely; rural students and those from less-educated families are flagged more readily. The sensitivity analysis sharpens the dilemma rather than resolving it: deleting 12 direct background attributes preserved cross-validated F1 for Random Forest but reduced test recall from 0.700 to 0.450 and AUROC from 0.821 to 0.731, while subgroup gaps narrowed in some slices, widened in others, and partly narrowed only because overall recall fell. Retained variables still carry proxy information, so neither the full nor the sensitivity model can claim fairness by construction. Calibration adds a separate deployment constraint: raw balanced-weight probabilities rank students usefully but overstate absolute risk, so scores must be recalibrated on representative local data — and thresholds re-derived — before any probability is communicated. The model is not useless — past failures, absences, and support variables carry genuine signal, and catching 14 of 20 at-risk students early could help those 14 — but the flag must be one input to human judgement, never a gatekeeper. A student the model does not flag must lose nothing.

## 8. Limitations

First, the sample is small and the test set holds only 20 at-risk students, so test metrics carry wide uncertainty, rankings are unstable, and subgroup estimates rest on handfuls of students. Repeated or nested cross-validation, or a larger dataset, would tighten estimates; bootstrap intervals are an honest substitute, not a cure. Second, the data describe two Portuguese secondary schools from around 2008; systems, technology access, and social context have changed, and transfer elsewhere cannot be assumed, as the Mathematics validation shows even within the dataset. Third, the binary target discards severity — scoring 2 versus 9 matters educationally but is invisible here — and the pass-mark threshold is one choice among several. A regression or ordinal formulation would retain severity at the cost of decision-focused evaluation and is a natural future direction.

Fourth, key predictors are absent: no learning-management-system activity, attendance trajectories, formative assessment, or teacher judgement, which modern systems use and which might catch the behaviourally quiet false negatives. Fifth, threshold selection from out-of-fold predictions of the tuned model carries mild optimism, since the same cross-validation informs hyperparameters and threshold; the untouched test set limits but does not eliminate this. Calibration estimates are likewise based on 130 test students with sparse high-probability bins, and the sensitivity analysis tests one particular excluded-attribute set; other definitions of sensitive or proxy attributes could give different trade-offs. Sixth, imbalance was handled by weighting, not resampling; SMOTE or threshold-cost optimisation under explicit institutional costs might trade precision and recall differently, and F1 weights false negatives and false positives equally, which a support service might not. Seventh, permutation importance is model-specific and associational (Fisher et al., 2019); no causal claim follows. Finally, prediction is not intervention: there is no evidence here that flagging improves outcomes, and such evidence is generally sparse (Alalawi et al., 2023).

## 9. Ethical Considerations

A risk score about a student is an intervention in that student's educational life and must be governed accordingly. The first risk is labelling: "at-risk" can stigmatise, lower expectations, and become self-fulfilling, especially if stored, shared, or treated as a property of the student rather than a temporary, context-dependent signal (Slade & Prinsloo, 2013). Access to flags should be restricted, flags should expire and be communicated as prompts to offer help, and they must never inform punishment, streaming, admissions, or other high-stakes decisions.

The second risk is bias. Features include sex, address type, parental education and jobs, guardian type, and school, and error rates are uneven across groups; even the sensitivity analysis cannot remove proxy pathways, and it reduced at-risk recall substantially, so attribute deletion must not be presented as a fairness fix (Baker & Hawn, 2022). Communicating miscalibrated raw probabilities as literal risk percentages would compound the harm by overstating individual risk; recalibrated probabilities, plain-language uncertainty, and subgroup calibration checks are therefore ethical as well as technical requirements. Responsible use requires subgroup monitoring with adequate samples, periodic re-audit, and willingness to withdraw or retrain a model burdening a protected or disadvantaged group. The third risk is privacy. This dataset is anonymised and openly licensed, but a deployed system would process identifiable records, requiring lawful basis, transparency, data minimisation, security, and retention limits; students and families should know prediction is occurring, what data it uses, and how to contest it.

Finally, identifying possible difficulty creates an obligation to act, with accountable human review and resourced support; prediction without intervention capacity merely sorts students (Prinsloo & Slade, 2017; Jayaprakash et al., 2014). Reviewers must be able to override in both directions — helping unflagged students and standing down flags context explains — as the false-negative profile shows. Academic-integrity ethics also apply: sources and libraries are cited, no external code or pretrained models were used, and generative-AI assistance is declared in Appendix C, with the student responsible for understanding, verifying, and defending every claim.

## 10. Conclusion and Future Work

Three classifiers for early identification of at-risk students were built and critically compared, excluding period grades so the prediction horizon remains useful. Random Forest performed best under a leakage-safe, cross-validated protocol (test F1 0.571, recall 0.700, AUROC 0.821), ahead of the MLP (F1 0.410, AUROC 0.813) and Logistic Regression (F1 0.400, AUROC 0.790), although wide, overlapping intervals make the ranking indicative rather than proven. Performance degraded sharply under domain shift, importance was dominated by contextual and aspirational variables, errors were uneven across subgroups, and some severely failing students were missed because their difficulty was invisible in the available variables. Excluding direct background attributes did not solve fairness and cost substantial recall, while raw probabilities overstated absolute risk until training-only recalibration was applied.

As a research artefact, it demonstrates reproducible, honest evaluation; as a deployable system it is not ready — no model trained on two schools in 2008 should be applied to present-day students elsewhere. Future work should pursue larger, current local datasets with richer behavioural signals; repeated cross-validation and calibration-aware thresholds under explicit intervention costs; ordinal or regression formulations retaining severity; and, most importantly, prospective evaluation of whether alerts plus resourced human support improve outcomes. Until then, the correct claim is modest: such systems can help decide where to look first, provided a human being does the looking.

---

## References

*Bibliographic source file: `report/references.bib` (18 verified entries). Fields that could not be verified, such as a DOI for Cortez and Silva (2008), are omitted rather than invented; verified DOI, publisher, and arXiv URLs are given as clickable links.*

Alalawi, K., Athauda, R., & Chiong, R. (2023). Contextualizing the current state of research on the use of machine learning for student performance prediction: A systematic literature review. *Engineering Reports, 5*(12), e12699. https://doi.org/10.1002/eng2.12699

Baker, R. S., & Hawn, A. (2022). Algorithmic bias in education. *International Journal of Artificial Intelligence in Education, 32*(4), 1052–1092. https://doi.org/10.1007/s40593-021-00285-9

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Christodoulou, E., Ma, J., Collins, G. S., Steyerberg, E. W., Verbakel, J. Y., & Van Calster, B. (2019). A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models. *Journal of Clinical Epidemiology, 110*, 12–22. https://doi.org/10.1016/j.jclinepi.2019.02.004

Cortez, P. (2008). *Student Performance* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T (Licence: CC BY 4.0)

Cortez, P., & Silva, A. M. G. (2008). Using data mining to predict secondary school student performance. *Proceedings of the 5th Future Business Technology Conference (FUBUTEC 2008)*. EUROSIS.

Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. *Journal of Machine Learning Research, 20*(177), 1–81. http://www.jmlr.org/papers/v20/18-760.html

Gardner, J., Brooks, C., & Baker, R. (2019). Evaluating the fairness of predictive student models through slicing analysis. *Proceedings of the 9th International Conference on Learning Analytics & Knowledge*, 225–234. https://doi.org/10.1145/3303772.3303791

Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems 35 (NeurIPS 2022), Datasets and Benchmarks Track*. https://arxiv.org/abs/2207.08815

He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239

Jayaprakash, S. M., Moody, E. W., Lauría, E. J., Regan, J. R., & Baron, J. D. (2014). Early alert of academically at-risk students: An open source analytics initiative. *Journal of Learning Analytics, 1*(1), 6–47. https://doi.org/10.18608/jla.2014.11.3

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15, 1–21. https://doi.org/10.1145/2382577.2382579

Prinsloo, P., & Slade, S. (2017). An elephant in the learning analytics room: The obligation to act. *Proceedings of the Seventh International Learning Analytics & Knowledge Conference*, 46–55. https://doi.org/10.1145/3027385.3027406

Romero, C., & Ventura, S. (2020). Educational data mining and learning analytics: An updated survey. *WIREs Data Mining and Knowledge Discovery, 10*(3), e1355. https://doi.org/10.1002/widm.1355

Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence, 1*(5), 206–215. https://doi.org/10.1038/s42256-019-0048-x

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

Slade, S., & Prinsloo, P. (2013). Learning analytics: Ethical issues and dilemmas. *American Behavioral Scientist, 57*(10), 1510–1529. https://doi.org/10.1177/0002764213479366

---

## Appendix A. Reproducibility Protocol

**Environment.** Python 3.12.3; scikit-learn 1.10.0; pandas 3.1.2; NumPy 2.5.5; Matplotlib 3.11.2 (pinned in `requirements.txt`). Headline random seed 42; Appendix D repeat/bootstrap/MLP seeds are documented in `src/robustness.py` and `results/robustness_metadata.json`. Approximate runtime: five to six minutes on a laptop-class CPU for the full and sensitivity suites, plus about five minutes for the Appendix D robustness suite.

**Commands.**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data   # fetch data from official UCI source
python -m src.train           # tune, evaluate, write results/
python -m tests.test_data     # leakage/threshold sanity checks
python -m tests.test_additional_analyses  # sensitivity/calibration checks
python -m src.robustness      # Appendix D robustness analyses
python -m tests.test_robustness  # robustness logic checks
```

**Data provenance.** UCI Machine Learning Repository, Student Performance dataset (Cortez, 2008), DOI 10.24432/C5TG7T, CC BY 4.0. Portuguese subset: 649 rows, 15.4% at-risk. Mathematics subset: 395 rows, 32.9% at-risk. SHA-256 hashes of the downloaded files are recorded in `results/run_metadata.json` together with versions, seed, split sizes, and the model selected by cross-validated F1. Raw data files are excluded from version control; the download script and `data/README.md` document access.

**Protocol checklist.** Stratified 80/20 split (519/130); five-fold stratified cross-validation on training data only for hyperparameters and thresholds; preprocessing inside pipelines fitted per fold; `G1`/`G2` excluded; balanced class weights; no SMOTE; test set used once for final evaluation; bootstrap confidence intervals from 2,000 resamples; Mathematics subset used only for external validation. Appendix D robustness checks fix the selected hyperparameters and original thresholds; the test set is not used to choose thresholds, seeds, or configurations.

## Appendix B. Hyperparameter Grids and Selected Values

| Model | Grid searched (CV, training data only) | Selected |
|---|---|---|
| Logistic Regression | alpha ∈ {0.1, 1, 10, 100} (≡ C ∈ {10, 1, 0.1, 0.01}) | alpha = 100 |
| Random Forest | n_estimators ∈ {300, 500}; max_depth ∈ {None, 5, 10}; min_samples_leaf ∈ {1, 2, 5} | 500 trees, depth 5, min. leaf 5 |
| MLP Neural Network | hidden_layer_sizes ∈ {(8,), (16,), (32,)}; alpha ∈ {0.01, 0.1, 1.0}; learning_rate_init ∈ {0.001, 0.01} | hidden (16,), alpha = 1.0, lr = 0.001 |

Decision thresholds selected on out-of-fold probabilities to maximise at-risk F1: Logistic Regression 0.51, Random Forest 0.47, MLP 0.43. Default-threshold (0.5) results are reported in Table 2 for comparison.

## Appendix C. Declarations

**External code and pretrained models.** No external code was copied; the implementation is original and built on the public scikit-learn, pandas, NumPy, and Matplotlib libraries. No pretrained models are used. The dataset is used under CC BY 4.0 with attribution to Cortez (2008) and Cortez and Silva (2008). Project code is released under the MIT licence; this licence does not apply to the dataset.

**Generative-AI assistance.** Generative-AI assistance was used during this project for literature organisation, code development support, analysis support, and drafting of documentation and report text. All experimental results were generated by running the committed code and were checked against the generated output files. The student reviewed the code, results, and text, and remains responsible for understanding, verifying, and defending all submitted work.

**Student details.** Mohammad Someli, Student ID 202614035, MSC 520 Artificial Intelligence, Fahad Bin Sultan University, instructor Mohammad A. Mezher, due 15 December 2026.


## Appendix D. Robustness Analyses

This appendix reports post-headline robustness checks implemented in `src/robustness.py` and summarised in `results/robustness_summary.md`. The headline split, selected hyperparameters, original thresholds, model choice, and main-text results are unchanged. The test set was not used to choose thresholds, seeds, or configurations. Because hyperparameters are fixed at their selected values, repeated cross-validation assesses partition and fitting stability rather than full nested-cross-validation generalisation. Reusing the selected configuration and training out-of-fold (OOF) probabilities also carries the mild optimism already disclosed in Section 8.

### D.1 Repeated cross-validation stability

Ten repeats of five-fold stratified cross-validation were run on the 519-student training set. In each repeat, OOF probabilities were generated for the fixed selected configuration and the F1 threshold was selected within that repeat's OOF probabilities.

**Table D1.** Repeated five-fold CV on the training set (10 repeats; fixed selected hyperparameters).

| Model | OOF F1 mean ± SD | OOF F1 median [IQR] | OOF AUROC mean ± SD | OOF AUPRC mean ± SD | Threshold median (range) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.514 ± 0.011 | 0.513 [0.509, 0.519] | 0.816 ± 0.006 | 0.474 ± 0.018 | 0.525 (0.51–0.60) |
| Random Forest | 0.533 ± 0.014 | 0.532 [0.527, 0.540] | 0.837 ± 0.004 | 0.491 ± 0.011 | 0.490 (0.44–0.54) |
| MLP Neural Network | 0.511 ± 0.015 | 0.516 [0.505, 0.519] | 0.813 ± 0.008 | 0.464 ± 0.023 | 0.500 (0.43–0.58) |

Random Forest had the highest OOF F1 in nine of ten repeats and the highest OOF AUROC in all ten. This supports the headline ranking under alternative training partitions, while the overlapping F1 distributions and threshold movement show that the exact operating point remains partition-sensitive.

### D.2 Paired bootstrap model differences

Paired bootstrap resampling (10,000 resamples) compared models on the same resampled held-out test students at the fixed original thresholds (Logistic Regression 0.51, Random Forest 0.47, MLP 0.43).

**Table D2.** Paired bootstrap differences on the held-out test set (Random Forest minus comparator).

| Comparison | F1 difference [95% CI]; P(diff. > 0) | AUROC difference [95% CI]; P(diff. > 0) | AUPRC difference [95% CI]; P(diff. > 0) |
|---|---:|---:|---:|
| RF − MLP | 0.161 [0.002, 0.338]; 0.976 | 0.009 [−0.046, 0.061]; 0.629 | 0.036 [−0.079, 0.172]; 0.734 |
| RF − Logistic Regression | 0.171 [0.005, 0.345]; 0.976 | 0.031 [−0.020, 0.084]; 0.888 | 0.063 [−0.011, 0.160]; 0.950 |

The paired analysis supports a Random Forest F1 advantage at the fixed operating thresholds, but both lower confidence limits are close to zero and the test set contains only 20 at-risk students. Ranking differences measured by AUROC and AUPRC remain inconclusive because their intervals include zero. The defensible claim is therefore a threshold-specific F1 advantage in this sample, not proven general superiority.

### D.3 Cost-sensitive Random Forest thresholds

Random Forest thresholds were derived only from training OOF probabilities. Cost rules minimise ratio × FN + FP over a 0.01 threshold grid, with ties resolved toward the highest threshold. The recall-target rule is the highest grid threshold whose OOF recall is at least 0.80, i.e. the least-flagging rule meeting that training recall target. Test results below are descriptive evaluation after applying each threshold unchanged.

**Table D3.** Random Forest operating points from training-OOF threshold rules.

| Rule | Threshold | OOF precision / recall / F1 | OOF FP / FN / flagged | Test precision / recall / F1 | Test FP / FN / flagged |
|---|---:|---:|---:|---:|---:|
| FN:FP cost 1:1 | 0.61 | 0.625 / 0.312 / 0.417 | 15 / 55 / 40 | 0.455 / 0.250 / 0.323 | 6 / 15 / 11 |
| FN:FP cost 2:1 | 0.57 | 0.569 / 0.412 / 0.478 | 25 / 47 / 58 | 0.462 / 0.300 / 0.364 | 7 / 14 / 13 |
| FN:FP cost 3:1 | 0.47 | 0.427 / 0.700 / 0.531 | 75 / 24 / 131 | 0.483 / 0.700 / 0.571 | 15 / 6 / 29 |
| FN:FP cost 5:1 | 0.30 | 0.314 / 0.938 / 0.470 | 164 / 5 / 239 | 0.305 / 0.900 / 0.456 | 41 / 2 / 59 |
| Recall target ≥ 0.80 | 0.38 | 0.337 / 0.812 / 0.476 | 128 / 15 / 193 | 0.333 / 0.800 / 0.471 | 32 / 4 / 48 |

The 3:1 cost rule reproduces the original 0.47 threshold, suggesting that the headline operating point implicitly values a missed at-risk student at roughly three false alarms under this training-cost calculation. More FN-averse rules catch more at-risk students but require substantially more follow-up capacity: the recall-target rule flags 48 of 130 test students to reach 0.80 test recall, compared with 29 flagged at the headline threshold. Threshold choice is therefore a resourcing and values decision, not a purely statistical one.

### D.4 G1/G2 ablation: near-target information

The same split and selected configurations were rerun with `G1` and `G2` added as numeric features. With-grades thresholds were selected from training OOF probabilities. These models are late-forecasting diagnostics only, not candidate early-warning models.

**Table D4.** Effect of adding period grades G1/G2 (same split and selected configurations).

| Model | With-grades threshold | OOF F1 / AUROC / AUPRC | Test precision / recall / F1 | Test AUROC / AUPRC | Change in test F1 / AUROC / AUPRC vs headline |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.57 | 0.721 / 0.949 / 0.761 | 0.548 / 0.850 / 0.667 | 0.930 / 0.728 | +0.267 / +0.140 / +0.375 |
| Random Forest | 0.52 | 0.773 / 0.966 / 0.806 | 0.531 / 0.850 / 0.654 | 0.947 / 0.790 | +0.082 / +0.125 / +0.374 |
| MLP Neural Network | 0.54 | 0.702 / 0.951 / 0.760 | 0.680 / 0.850 / 0.756 | 0.936 / 0.761 | +0.345 / +0.123 / +0.382 |

Period grades contain substantial near-target information, as expected. The gain confirms why including them would inflate performance while defeating the early-warning purpose: by the time `G2` is known, much of the intervention window has passed. The headline exclusion is therefore a deliberate validity choice, not an oversight.

### D.5 MLP initialisation-seed stability

The selected MLP configuration was trained on the training set with 20 initialisation seeds (0–19) and evaluated at the fixed original threshold of 0.43. No seed was selected using test performance. Across seeds, test precision averaged 0.439 (SD 0.057), recall 0.500 (SD 0.095), F1 0.465 (SD 0.067; median 0.463; range 0.326–0.571), AUROC 0.795 (SD 0.025), and AUPRC 0.390 (SD 0.031). The simple probability ensemble across all 20 seeds achieved precision 0.450, recall 0.450, F1 0.450, AUROC 0.814, and AUPRC 0.414, flagging 20 test students.

Seed variation is material for a single MLP on 519 training students, and the headline seed-42 MLP test F1 of 0.410 sits below the 20-seed mean. The ensemble improves on the headline MLP F1 but remains below Random Forest F1 (0.571); it is reported as a stability diagnostic, not adopted as a replacement headline model after seeing test results.

![Figure 7. Robustness overview: repeated-CV OOF F1 distributions, paired bootstrap F1 differences, Random Forest cost-sensitive operating points, and MLP seed-stability distribution. The headline protocol is unchanged.](../results/figures/robustness_overview.png)

Overall, the robustness package strengthens the headline interpretation without overstating it: Random Forest's advantage is stable across training partitions and supported for threshold-specific test F1 by paired resampling, but ranking superiority is not established, MLP results depend appreciably on initialisation, higher recall requires many more flags, and period grades would make the task substantially easier precisely because they arrive too late.
