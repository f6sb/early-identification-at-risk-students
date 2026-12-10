# Early Identification of At-Risk Students Using Machine Learning

**MSC 520 Artificial Intelligence — Individual Project**
Fahad Bin Sultan University, College of Computing
Instructor: Mohammad A. Mezher
Student: [OFFICIAL ENGLISH NAME — TO ADD] · Student ID: [STUDENT ID — TO ADD]
Due: 15 December 2026

## Problem statement

Can students at risk of failing be identified *early* — before any period
grades are known — from demographic, family, school-related, and lifestyle
information? This project builds and compares three classifiers for that
task and examines not only which performs best, but also who the model
misses and whether its errors fall unevenly across student groups.

**Target:** binary at-risk label, `at_risk = 1` if the final grade
`G3 < 10` (below the Portuguese pass mark of 10/20), else `0`.

**Key design decision — no near-target leakage:** the first- and
second-period grades `G1` and `G2` are excluded from the features. They
correlate strongly with `G3`, so including them would inflate accuracy
while destroying the early-warning purpose: by the time `G2` is known,
there is little time left to intervene.

## Dataset

UCI Machine Learning Repository **Student Performance** dataset
(Cortez & Silva, 2008; DOI 10.24432/C5TG7T; CC BY 4.0).

- Primary: Portuguese subset, 649 students, 15.4% at-risk.
- External validation only: Mathematics subset, 395 students, 32.9% at-risk
  (never used for training, tuning, or model selection).
- Raw data is not committed; see [data/README.md](data/README.md) for
  source, license, and download instructions.

## Models compared

| Model | Role |
|---|---|
| Logistic Regression | Interpretable baseline |
| Random Forest | AI algorithm 1 (tree ensemble) |
| MLP Neural Network | AI algorithm 2 (neural network) |

Experimental protocol:

- Stratified 80/20 train/test split (519/130); the test set is reserved
  for final evaluation and never used for tuning or threshold choice.
- 5-fold stratified cross-validation within the training data for
  hyperparameter and decision-threshold selection (F1 for the at-risk
  class). The CV-tuned threshold is reported alongside the default 0.5.
- All preprocessing sits inside scikit-learn Pipelines, refit on each
  training fold to prevent leakage: median imputation for numeric/ordinal
  features (ordinals such as parental education keep their ordered
  values), mode imputation plus one-hot encoding for nominal categoricals,
  and standard scaling **only** for Logistic Regression and the MLP
  (Random Forest receives unscaled values).
- Class imbalance (15.4% at-risk) is handled with balanced class weights;
  no SMOTE or other resampling is used.
- Limited, documented tuning grids: Random Forest
  `n_estimators`/`max_depth`/`min_samples_leaf`; MLP hidden layer
  size/`alpha`/learning rate; Logistic Regression regularisation.
- The Mathematics subset is used only as external / domain-shift
  validation, clearly separated from model selection.

Documented deviations from a textbook protocol, with reasons:

- Logistic Regression is tuned over `alpha` rather than `C` because
  scikit-learn ≥ 1.10 deprecates `C`; the grid `alpha ∈ {0.1, 1, 10, 100}`
  is exactly `C ∈ {10, 1, 0.1, 0.01}`.
- `MLPClassifier` has no `class_weight` parameter, so a small wrapper
  (`BalancedMLPClassifier` in `src/models.py`) passes balanced sample
  weights computed from each training fold's labels — the same correction
  the other models get from `class_weight='balanced'`.
- The MLP uses no early stopping: its internal validation split is tiny
  and imbalanced here and halted training almost immediately in initial
  experiments; regularisation plus CV size selection is used instead.

## Results

Cross-validation on the training set (5-fold, mean ± SD) and held-out
test performance at each model's CV-tuned threshold. The test set contains
130 students, 20 of them at-risk, so intervals are wide and rankings must
be read with the bootstrap confidence intervals in `results/bootstrap_ci.csv`.

| Model | CV F1 | CV AUROC | Tuned threshold | Test accuracy | Test precision | Test recall | Test F1 | Test AUROC | Test AUPRC |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.508 ± 0.073 | 0.804 ± 0.065 | 0.51 | 0.792 | 0.360 | 0.450 | 0.400 | 0.790 | 0.353 |
| **Random Forest** | **0.520 ± 0.116** | **0.839 ± 0.052** | 0.47 | 0.838 | 0.483 | **0.700** | **0.571** | **0.821** | **0.416** |
| MLP Neural Network | 0.479 ± 0.101 | 0.797 ± 0.065 | 0.43 | 0.823 | 0.421 | 0.400 | 0.410 | 0.813 | 0.380 |

At the default 0.5 threshold, test F1 was 0.480 (Logistic Regression),
0.545 (Random Forest), and 0.324 (MLP): CV threshold tuning helped the
Random Forest and MLP on the test set but not the baseline, which is
itself a reminder that a 20-positive test set makes threshold effects
noisy. Full per-threshold tables are in `results/metrics_test.csv`.

**Reading of the results (to be developed in the report):** Random Forest
performs best on this small tabular dataset, catching 14 of 20 at-risk
students at its tuned threshold. The MLP ranks students almost as well
(AUROC 0.813 vs 0.821) but converts fewer of them into correct positive
calls, consistent with neural networks needing more data. Under external
domain shift to the Mathematics subset, all models degrade sharply
(AUROC 0.63–0.66; best F1 0.464 for the Logistic Regression baseline),
showing that a model fitted to one subject/context does not transfer
unchanged to another. Permutation importance for the Random Forest is
dominated by `school` and `higher` (wants higher education), followed by
`guardian` and past `failures`; these are associations, not causes, and
the prominence of `school` raises fairness questions discussed in the
report.

Full tables, figures, bootstrap confidence intervals, fairness slices, and
the error profile are in [results/](results/), with a generated narrative
summary in [results/summary.md](results/summary.md). Every number above
comes from an actual run of `python -m src.train`; run metadata (versions,
seed, data hashes) is in `results/run_metadata.json`.

## How to run

Requires Python 3.12 (developed and verified on 3.12.3).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data   # fetch data from official UCI source
python -m src.train           # tune, evaluate, write results/
python -m tests.test_data     # sanity checks (no data needed)
```

Runtime is roughly 3 minutes on a laptop-class CPU, dominated by the
MLP grid search and out-of-fold threshold selection. Random seed is
fixed at 42 everywhere.

## Repository structure

```
├── README.md                  # this file
├── requirements.txt           # pinned dependencies
├── LICENSE                    # MIT (code only; data is CC BY 4.0)
├── data/
│   ├── README.md              # dataset source, license, access
│   └── raw/                   # downloaded CSVs (git-ignored)
├── src/
│   ├── config.py              # paths, seed, target definition
│   ├── data.py                # loading, feature lists, at-risk label
│   ├── download_data.py       # official UCI download
│   ├── models.py              # preprocessing + three models + grids
│   ├── evaluate.py            # metrics, bootstrap CIs, fairness, errors
│   └── train.py               # end-to-end experiment, writes results/
├── tests/test_data.py         # leakage/threshold sanity checks
├── results/                   # generated tables, figures, summary
├── report/outline.md          # report outline (final PDF to be added)
└── slides/outline.md          # slides outline (final deck to be added)
```

## Ethics and limitations (summary)

The data covers secondary-school students in two Portuguese schools circa
2008; findings do not automatically transfer to other contexts. A risk
score must be used to offer support, never to punish, label, or make
high-stakes decisions about individual students, and a human must remain
in the loop. Sensitive attributes are present in the features, so group
error rates are reported in `results/fairness_slices.csv` and discussed
critically in the report. Permutation importance shows association, not
causation.

## Declaration of external code and generative-AI assistance

- No external code was copied; the implementation in `src/` is original
  and built on the public scikit-learn, pandas, NumPy, and Matplotlib
  libraries (pinned in `requirements.txt`). No pretrained models are used.
- Generative-AI assistance was used during development for code drafting,
  documentation, and analysis support. [STUDENT TO REVIEW AND CONFIRM THE
  EXACT WORDING OF THIS DECLARATION BEFORE SUBMISSION.] All results were
  generated by running the committed code, and the student is responsible
  for understanding, verifying, and defending the submitted work.
