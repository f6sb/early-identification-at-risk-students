# Early Identification of At-Risk Students Using Machine Learning

![Model comparison on the held-out Portuguese test set](results/figures/model_comparison.png)

Can students at risk of failing be identified *early* — before any period grades are known — from demographic, family, school-related, and lifestyle information? This project builds and compares three classifiers for that task and examines not only which performs best, but also who the model misses and whether its errors fall unevenly across student groups.

The target is a binary at-risk label: `at_risk = 1` if the final grade `G3 < 10` (below the Portuguese pass mark of 10/20), else `0`. The first- and second-period grades `G1` and `G2` are deliberately excluded from the features. They correlate strongly with `G3`, so including them would inflate accuracy while destroying the early-warning purpose: by the time `G2` is known, there is little time left to intervene.

Under a leakage-safe protocol — stratified split, cross-validation on the training data only, preprocessing inside scikit-learn Pipelines — **Random Forest** was the best-supported model, catching 14 of 20 at-risk students in the held-out test set (recall 0.700, F1 0.571, AUROC 0.821). The MLP Neural Network ranked students almost as well (AUROC 0.813) but converted fewer of them into correct positive calls (F1 0.410), and the Logistic Regression baseline reached F1 0.400. Because the test set contains only 20 at-risk students, these differences are reported with bootstrap confidence intervals and robustness checks rather than as definitive superiority. Under external domain shift to the Mathematics subset, all models degrade sharply, showing that a model fitted to one subject and context does not transfer unchanged to another.

**MSC 520 Artificial Intelligence — Individual Project**
Fahad Bin Sultan University, College of Computing
Instructor: Mohammad A. Mezher
Student: Mohammad Someli · Student ID: 202614035
Due: 15 December 2026

**Deliverables:**

- [Technical report (PDF)](report/report.pdf)
- [Report source (Markdown)](report/report.md)
- [Presentation (PPTX)](slides/slides.pptx)
- [Presentation (PDF)](slides/slides.pdf)
- [Results summary](results/summary.md)
- [Robustness summary](results/robustness_summary.md)

> **Status:** experiments, sensitivity, calibration, and robustness analyses, report, and slides are complete and pushed to this private repository. The final submission version is tagged `v1.0-submission`. Instructor access is still to be completed.

## Quick Start Guide 🚀

### Prerequisites ⚙️

- Python 3.12 (developed and verified on 3.12.3)
- A laptop-class CPU is sufficient; no GPU is required
- Internet access for the one-time dataset download from the official UCI source

### Install Python Dependencies 🐍

Create a virtual environment and install the pinned experiment dependencies:

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install the pinned versions used to generate the committed results
pip install -r requirements.txt
```

The pinned dependencies are scikit-learn, pandas, NumPy, and Matplotlib (see [`requirements.txt`](requirements.txt)).

### Download the Dataset 📥

Raw data is not committed to this repository. Fetch it from the official UCI source:

```bash
# Download the UCI Student Performance dataset into data/raw/
python -m src.download_data
```

This writes `data/raw/student-por.csv` (Portuguese, 649 students) and `data/raw/student-mat.csv` (Mathematics, 395 students). See [`data/README.md`](data/README.md) for source, license, and attribution details.

### Run Experiments 🧪

#### Headline experiment

Tunes all three models by 5-fold cross-validation on the training set, selects decision thresholds from out-of-fold probabilities, evaluates once on the held-out test set, and writes tables, figures, and summaries to [`results/`](results/):

```bash
# Train, tune, and evaluate Logistic Regression, Random Forest, and MLP
# Also runs the sensitivity and calibration analyses
python -m src.train
```

Runtime is roughly 5–6 minutes on a laptop-class CPU, dominated by the full and sensitivity MLP grid searches and out-of-fold threshold selection. The headline random seed is fixed at 42.

#### Robustness analyses (Appendix D)

Repeated cross-validation stability, paired bootstrap differences, cost-sensitive thresholds, the G1/G2 ablation, and MLP seed stability — all with the selected hyperparameters and original thresholds fixed, so the headline model and results do not change:

```bash
# Run the Appendix D robustness checks (about 5 minutes)
python -m src.robustness
```

#### Tests ✅

```bash
# Leakage and threshold-selection sanity checks
python -m tests.test_data

# Sensitivity and calibration logic checks
python -m tests.test_additional_analyses

# Robustness logic checks
python -m tests.test_robustness
```

#### Rebuild the report and slides 📄

Report and presentation building uses separate build-only dependencies:

```bash
# Install build-only dependencies
pip install -r requirements-build.txt

# Rebuild the report PDF and the presentation
python report/build_report.py
python slides/build_slides.py
libreoffice --headless --convert-to pdf --outdir slides slides/slides.pptx
```

## Dataset 📚

UCI Machine Learning Repository **Student Performance** dataset (Cortez & Silva, 2008; DOI [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T); CC BY 4.0).

- **Primary:** Portuguese subset, 649 students, 15.4% at-risk.
- **External validation only:** Mathematics subset, 395 students, 32.9% at-risk (never used for training, tuning, or model selection).
- **Features:** the 30 attributes remaining after excluding `G1`, `G2`, and the label source `G3` — demographic, family, school-related, and lifestyle variables.
- Raw data is not committed; see [`data/README.md`](data/README.md) for source, license, and download instructions.

## Models and Experimental Protocol 🔬

| Model | Role |
|---|---|
| Logistic Regression | Interpretable baseline |
| Random Forest | AI algorithm 1 (tree ensemble) |
| MLP Neural Network | AI algorithm 2 (neural network) |

Experimental protocol:

- Stratified 80/20 train/test split (519/130); the test set is reserved for final evaluation and never used for tuning or threshold choice.
- 5-fold stratified cross-validation within the training data for hyperparameter and decision-threshold selection (F1 for the at-risk class). The CV-tuned threshold is reported alongside the default 0.5.
- All preprocessing sits inside scikit-learn Pipelines, refit on each training fold to prevent leakage: median imputation for numeric/ordinal features (ordinals such as parental education keep their ordered values), mode imputation plus one-hot encoding for nominal categoricals, and standard scaling **only** for Logistic Regression and the MLP (Random Forest receives unscaled values).
- Class imbalance (15.4% at-risk) is handled with balanced class weights; no SMOTE or other resampling is used.
- Limited, documented tuning grids: Random Forest `n_estimators`/`max_depth`/`min_samples_leaf`; MLP hidden layer size/`alpha`/learning rate; Logistic Regression regularisation.
- The Mathematics subset is used only as external / domain-shift validation, clearly separated from model selection.

Documented deviations from a textbook protocol, with reasons:

- Logistic Regression is tuned over `alpha` rather than `C` because scikit-learn ≥ 1.10 deprecates `C`; the grid `alpha ∈ {0.1, 1, 10, 100}` is exactly `C ∈ {10, 1, 0.1, 0.01}`.
- `MLPClassifier` has no `class_weight` parameter, so a small wrapper (`BalancedMLPClassifier` in `src/models.py`) passes balanced sample weights computed from each training fold's labels — the same correction the other models get from `class_weight='balanced'`.
- The MLP uses no early stopping: its internal validation split is tiny and imbalanced here and halted training almost immediately in initial experiments; regularisation plus CV size selection is used instead.

Selected hyperparameters: Logistic Regression `alpha=100`; Random Forest `n_estimators=500`, `max_depth=5`, `min_samples_leaf=5`; MLP hidden layer `(16,)`, `alpha=1.0`, learning rate `0.001`.

## Results 📊

Cross-validation on the training set (5-fold, mean ± SD) and held-out test performance at each model's CV-tuned threshold. The test set contains 130 students, 20 of them at-risk, so intervals are wide and rankings must be read with the bootstrap confidence intervals in [`results/bootstrap_ci.csv`](results/bootstrap_ci.csv).

| Model | CV F1 | CV AUROC | Tuned threshold | Test accuracy | Test precision | Test recall | Test F1 | Test AUROC | Test AUPRC |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.508 ± 0.073 | 0.804 ± 0.065 | 0.51 | 0.792 | 0.360 | 0.450 | 0.400 | 0.790 | 0.353 |
| **Random Forest** | **0.520 ± 0.116** | **0.839 ± 0.052** | 0.47 | 0.838 | 0.483 | **0.700** | **0.571** | **0.821** | **0.416** |
| MLP Neural Network | 0.479 ± 0.101 | 0.797 ± 0.065 | 0.43 | 0.823 | 0.421 | 0.400 | 0.410 | 0.813 | 0.380 |

Random Forest confusion counts at its tuned threshold: TP 14, FN 6, FP 15, TN 95 — it flags 29 of 130 students for follow-up and catches 14 of the 20 who are actually at-risk.

At the default 0.5 threshold, test F1 was 0.480 (Logistic Regression), 0.545 (Random Forest), and 0.324 (MLP): CV threshold tuning helped the Random Forest and MLP on the test set but not the baseline, which is itself a reminder that a 20-positive test set makes threshold effects noisy. Full per-threshold tables are in [`results/metrics_test.csv`](results/metrics_test.csv).

**Reading of the results (developed fully in the report):** Random Forest performs best on this small tabular dataset, catching 14 of 20 at-risk students at its tuned threshold. The MLP ranks students almost as well (AUROC 0.813 vs 0.821) but converts fewer of them into correct positive calls, consistent with neural networks needing more data. Permutation importance for the Random Forest is dominated by `school` and `higher` (wants higher education), followed by `guardian` and past `failures`; these are associations, not causes, and the prominence of `school` raises fairness questions discussed in the report.

### Headline model and external-validation framing 🌍

Random Forest is the headline model because it was selected by cross-validation F1 on the Portuguese training data, not because it happened to score highest on the small held-out test set. That selection must still be read with uncertainty: the test set contains only 20 at-risk students, bootstrap intervals are wide and overlapping, and the MLP's AUROC is close to the Random Forest's. The defensible claim is therefore that Random Forest was the best-supported model under the approved protocol on this dataset, not that it is universally superior to neural networks.

The weaker Mathematics results are retained deliberately as a critical domain-shift analysis. Mathematics was never used for training, tuning, threshold choice, or model selection, and its degradation is reported rather than hidden: AUROC falls to 0.63–0.66 across models (best F1 0.464 for the Logistic Regression baseline; Random Forest recall falls to 0.223, F1 0.322). The transfer gap is itself a finding: a model fitted to Portuguese-language students in two schools, with a 15.4% at-risk rate, does not transfer unchanged to Mathematics students with a 32.9% at-risk rate. Any real deployment would need local validation, recalibration, and monitoring in the new context before scores were used for triage.

### Sensitivity analysis: excluding sensitive/proxy attributes ⚖️

All three models were rerun under the identical split, 5-fold CV, tuning grids, balanced weighting, leakage-safe pipelines, and out-of-fold threshold selection, after excluding 12 direct demographic, geographic, institutional, and family-background attributes: `age`, `school`, `sex`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `guardian`, and `reason`. These are either protected/demographic, geographic or institutional, or family-background variables that can encode socioeconomic status and are not directly actionable by a support team. The 18 retained variables are mainly school-experience, support, behaviour, aspiration, and lifestyle measures. They are **not** proxy-free: `paid`, `internet`, `nursery`, `famsup`, `traveltime`, and `higher` can still correlate with socioeconomic circumstances or aspirations, while `Dalc`, `Walc`, `health`, and `romantic` are sensitive lifestyle variables. This analysis tests dependence on the direct background set; it does not solve fairness.

| Model | CV F1 full → sensitivity | CV AUROC full → sensitivity | Test F1 full → sensitivity | Test recall full → sensitivity | Test AUROC full → sensitivity | Test AUPRC full → sensitivity |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.508 → 0.469 | 0.804 → 0.756 | 0.400 → 0.360 | 0.450 → 0.450 | 0.790 → 0.692 | 0.353 → 0.291 |
| Random Forest | 0.520 → 0.524 | 0.839 → 0.750 | 0.571 → 0.450 | 0.700 → 0.450 | 0.821 → 0.731 | 0.416 → 0.415 |
| MLP Neural Network | 0.479 → 0.494 | 0.797 → 0.744 | 0.410 → 0.400 | 0.400 → 0.400 | 0.813 → 0.677 | 0.380 → 0.320 |

Random Forest was again selected within the sensitivity suite by CV F1 (0.524). The pattern is a performance/equity trade-off, not a free fairness win: CV F1 was preserved for Random Forest and the MLP, but CV AUROC fell for every model and held-out AUROC fell by 0.090–0.136, showing that the excluded background attributes carry substantial ranking signal. Most importantly for triage, sensitivity Random Forest test recall fell from 0.700 (14/20 at-risk students caught) to 0.450 (9/20), even though its AUPRC was essentially unchanged (0.416 → 0.415).

Fairness slices for the selected sensitivity Random Forest also do not show uniform improvement. The sex recall gap narrowed (full: F 0.800, M 0.600; sensitivity: F 0.400, M 0.500) and the parental-education recall gap narrowed (full: higher 0.286, lower 0.923; sensitivity: higher 0.286, lower 0.538), but partly because overall recall fell. The address recall gap widened (full: rural 0.667, urban 0.727; sensitivity: rural 0.333, urban 0.545), while false-positive-rate gaps remained material. With only 130 test students and 20 at-risk cases, subgroup differences are noisy; the defensible conclusion is that removing direct background attributes changes who is missed and reduces ranking/recall performance, while proxy leakage through retained variables remains possible.

### Calibration analysis 🎯

Calibration was assessed on the held-out test set with Brier score, expected calibration error (ECE), and a reliability diagram using 5 equal-width probability bins on [0, 1]. ECE is the count-weighted mean absolute gap between mean predicted probability and observed at-risk rate across bins. An exploratory Platt (sigmoid) recalibrator was fitted only on out-of-fold training probabilities and then applied to the test set; it was not fitted or chosen using test labels and does not change the classification thresholds above.

| Model | Raw mean predicted probability | Raw Brier | Raw ECE | Platt-recalibrated mean probability | Platt Brier | Platt ECE |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.392 | 0.172 | 0.239 | 0.135 | 0.120 | 0.041 |
| Random Forest | 0.327 | 0.137 | 0.173 | 0.156 | 0.109 | 0.055 |
| MLP Neural Network | 0.198 | 0.126 | 0.064 | 0.099 | 0.128 | 0.099 |

Observed test prevalence was 0.154, and a constant training-prevalence reference had Brier score 0.130. Raw Logistic Regression and Random Forest probabilities therefore overstate absolute risk substantially — consistent with balanced class weighting improving minority-class detection while inflating probability scale — so their raw scores should be used for ranking/threshold-based referral, not quoted as literal individual risk percentages. The raw MLP was closest on ECE/Brier, but its highest bin was unstable (6 students, mean predicted probability 0.906, observed at-risk rate 0.167), so it should not be over-trusted either. Training-only Platt recalibration improved Brier/ECE for Logistic Regression and Random Forest on this test set, with recalibrated Random Forest reaching Brier 0.109 and ECE 0.055, but worsened the MLP (Brier 0.126 → 0.128; ECE 0.064 → 0.099). Recalibration is therefore a promising deployment step for the headline Random Forest, subject to local validation and a training-derived operating threshold, not a guarantee from this small test set.

### Robustness checks (Appendix D) 🛡️

Post-headline robustness analyses in `src/robustness.py` fix the selected hyperparameters and original thresholds and do not change the headline model or results. Across 10 repeats of 5-fold CV on the training set, Random Forest OOF F1 averaged 0.533 (SD 0.014), versus 0.514 (SD 0.011) for Logistic Regression and 0.511 (SD 0.015) for the MLP; Random Forest had the highest OOF F1 in nine repeats and the highest OOF AUROC in all ten. Paired bootstrap resampling of the held-out test set supports a Random Forest F1 advantage at the fixed thresholds (RF − MLP: 0.161, 95% CI [0.002, 0.338]; RF − Logistic Regression: 0.171, 95% CI [0.005, 0.345]), but AUROC/AUPRC differences remain inconclusive. A 3:1 FN:FP cost rule derived from training OOF probabilities reproduces the original Random Forest threshold of 0.47; reaching 0.80 test recall under the training recall-target rule would flag 48 of 130 students. Adding G1/G2 substantially improves every model (for example Random Forest test AUROC 0.821 → 0.947), confirming that period grades carry near-target information and must remain excluded from the early-warning model. Across 20 MLP initialisation seeds, test F1 averaged 0.465 (SD 0.067; range 0.326–0.571), and the probability ensemble reached F1 0.450, still below Random Forest at 0.571. Full tables, methods, and caveats are in [`results/robustness_summary.md`](results/robustness_summary.md) and Appendix D of the report.

![Robustness overview](results/figures/robustness_overview.png)

Full tables, figures, bootstrap confidence intervals, fairness slices, and the error profile are in [`results/`](results/), with generated narrative summaries in [`results/summary.md`](results/summary.md) and [`results/robustness_summary.md`](results/robustness_summary.md). Headline numbers come from `python -m src.train` and robustness numbers from `python -m src.robustness`; run metadata are in [`results/run_metadata.json`](results/run_metadata.json) and [`results/robustness_metadata.json`](results/robustness_metadata.json).

## Repository Structure 🗂️

```text
├── README.md                  # this file
├── requirements.txt           # pinned experiment dependencies
├── requirements-build.txt     # report/slides build dependencies
├── LICENSE                    # MIT (code only; data is CC BY 4.0)
├── data/
│   ├── README.md              # dataset source, license, access
│   └── raw/                   # downloaded CSVs (git-ignored)
├── src/
│   ├── config.py              # paths, seed, target definition
│   ├── data.py                # loading, feature/sensitivity lists, label
│   ├── download_data.py       # official UCI download
│   ├── models.py              # preprocessing + three models + grids
│   ├── evaluate.py            # metrics, calibration, fairness, errors
│   ├── train.py               # end-to-end experiment, writes results/
│   └── robustness.py          # Appendix D robustness analyses
├── tests/                     # leakage, sensitivity, calibration, robustness checks
├── results/                   # generated tables, figures, summary
├── report/
│   ├── report.md              # editable report source
│   ├── report.pdf             # formatted report (21 pages incl. refs/appendices)
│   ├── references.bib         # verified bibliography
│   ├── build_report.py        # Markdown -> PDF builder
│   └── outline.md             # original report outline
└── slides/
    ├── slides.pptx            # 9-slide presentation with speaker notes
    ├── slides.pdf             # PDF export of the presentation
    ├── build_slides.py        # presentation builder
    └── outline.md             # original slides outline
```

## Notes 📝

- The data covers secondary-school students in two Portuguese schools circa 2008; findings do not automatically transfer to other contexts, countries, levels (e.g. university), or time periods.
- A risk score must be used to offer support, never to punish, label, or make high-stakes decisions about individual students, and a human must remain in the loop.
- Sensitive attributes are present in the full-feature model, so group error rates are reported in [`results/fairness_slices.csv`](results/fairness_slices.csv), a sensitive/proxy-attribute sensitivity analysis is reported in [`results/sensitivity_comparison.csv`](results/sensitivity_comparison.csv), and both are discussed critically in the report. Removing direct background attributes does not remove proxy leakage or prove fairness.
- Raw balanced-weight probabilities are miscalibrated as absolute risks, so calibration results in [`results/calibration_metrics.csv`](results/calibration_metrics.csv) should govern how scores are communicated.
- Permutation importance shows association, not causation.
- The Mathematics subset is a domain-shift check only; it was never used for training, tuning, threshold choice, or model selection.
- Code in this repository is MIT-licensed (see [`LICENSE`](LICENSE)); the dataset remains CC BY 4.0 with attribution as cited below.

## Citation 📜

If you use the dataset, please cite the original source:

```bibtex
@misc{cortez2008student,
  author       = {Cortez, Paulo},
  title        = {Student Performance},
  year         = {2008},
  publisher    = {UCI Machine Learning Repository},
  doi          = {10.24432/C5TG7T},
  url          = {https://doi.org/10.24432/C5TG7T}
}

@inproceedings{cortez2008using,
  author    = {Cortez, Paulo and Silva, Alice},
  title     = {Using Data Mining to Predict Secondary School Student Performance},
  booktitle = {Proceedings of the 5th Annual Future Business Technology Conference (FUBUTEC 2008)},
  pages     = {5--12},
  year      = {2008}
}
```

## Declaration of External Code and Generative-AI Assistance 🤖

- No external code was copied; the implementation in `src/` is original and built on the public scikit-learn, pandas, NumPy, and Matplotlib libraries (pinned in `requirements.txt`). No pretrained models are used.
- Generative-AI assistance was used during development for code drafting, documentation, and analysis support. All results were generated by running the committed code, and the student is responsible for understanding, verifying, and defending the submitted work.
