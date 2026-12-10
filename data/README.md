# Dataset

## Source

**Student Performance** dataset, UCI Machine Learning Repository (dataset 320).

- Landing page: https://archive.ics.uci.edu/dataset/320/student+performance
- DOI: [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T)
- License: **CC BY 4.0** (attribution required; see citation below)
- Collected from two Portuguese secondary schools using school reports and
  questionnaires. Two subsets: Portuguese language (`student-por.csv`,
  649 students) and Mathematics (`student-mat.csv`, 395 students), each with
  33 attributes covering demographics, family background, school-related
  factors, lifestyle, absences, and three period grades (G1, G2, G3 on a
  0–20 scale).

## How to obtain the data

Raw data is **not committed** to this repository. Download it from the
official UCI source with:

```bash
python -m src.download_data
```

This fetches the official UCI zip, unwraps it, and writes
`data/raw/student-por.csv` and `data/raw/student-mat.csv`. The script prints
the SHA-256 of the downloaded archive; the hashes of the extracted CSVs used
for the committed results are recorded in `results/run_metadata.json`.

## How the data is used in this project

- **Primary dataset:** Portuguese subset (649 students).
- **External validation only:** Mathematics subset (395 students). It is
  never used for training, tuning, or model selection.
- **Target:** binary at-risk label, `at_risk = 1` if final grade `G3 < 10`
  (below the Portuguese pass mark), else `0`.
- **Leakage control:** `G1` and `G2` (first/second period grades) are
  excluded from the features. They correlate strongly with `G3`, so using
  them would inflate performance and destroy the early-warning purpose:
  the model must flag risk *before* period grades are known. `G3` is used
  only to construct the label.
- **Features:** the remaining 30 attributes (13 numeric/ordinal, 17
  categorical; see `src/data.py`).

## Citation

> Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning
> Repository. https://doi.org/10.24432/C5TG7T
>
> Cortez, P., & Silva, A. (2008). Using data mining to predict secondary
> school student performance. *Proceedings of the 5th Annual Future
> Business Technology Conference (FUBUTEC 2008)*, 5–12.

## Ethics and limitations of the data

The data describes secondary-school students in two Portuguese schools
circa 2008. It is anonymised and publicly licensed, but it is not
representative of other countries, levels (e.g. university), or time
periods. Sensitive attributes (sex, parental education/jobs, alcohol use)
are present; a model trained on them must be used to offer support, never
to punish or to make high-stakes decisions about individual students.
See the report outline for the full discussion.
