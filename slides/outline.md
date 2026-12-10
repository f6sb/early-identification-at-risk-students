# Slides outline (placeholder — final slides not yet built)

Target: 8–10 slides, per the MSC 520 assignment brief. Numbers from
`results/` only.

1. **Title** — Early identification of at-risk students; Mohammad Someli
   (Student ID: 202614035), MSC 520 Artificial Intelligence.
2. **Problem** — Why predict risk *before* period grades exist?
3. **Data** — UCI Student Performance (Portuguese, 649), target G3 < 10,
   G1/G2 excluded to prevent leakage.
4. **Approach** — Shared preprocessing pipeline; Logistic Regression
   baseline vs Random Forest vs MLP; CV tuning, held-out test.
5. **Results** — Headline table/chart (F1, recall, AUROC) with CIs.
6. **External validation** — Mathematics subset; what changed and why.
7. **What drives predictions** — Permutation importance; error profile.
8. **Fairness and ethics** — Group slices, labelling risk, support not
   punishment, human oversight.
9. **Limitations and conclusion** — Small/old/single-context data; which
   model wins and why; future work.
10. **Demo / reproducibility** — How to run; repository structure; Q&A.
