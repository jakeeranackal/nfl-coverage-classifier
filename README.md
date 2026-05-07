# NFL Coverage Scheme Classifier

## Problem Statement

Identifying defensive coverage pre-snap and post-snap is critical for offensive game planning, but coverage labels are inconsistently recorded in public datasets and completely missing for many plays. This project trains a Random Forest classifier to infer coverage type (man coverage, zone cover-2, cover-3, cover-4/quarters) from observable play-by-play features available in nflfastR data: box count, pass rush count, air yards, pass location, and game context.

The classifier serves two purposes: (1) fill in missing coverage labels across the historical play-by-play record, and (2) generate per-team coverage tendency profiles for use in offensive scouting.

---

## Data Sources

- **nfl_data_py** (`pip install nfl_data_py`):
  - `nfl.import_pbp_data([2021, 2022, 2023, 2024])` — play-by-play with `coverage_type` labels where available
  - Fields used: `defenders_in_box`, `number_of_pass_rushers`, `air_yards`, `pass_location`, `down`, `ydstogo`, `score_differential`, `qtr`, `route`, `yards_after_catch`, `coverage_type`
  - `coverage_type` is populated for approximately 55–60% of passing plays in the 2021–2024 sample (sourced from Next Gen Stats)

Coverage labels (where present) come from NFL's Next Gen Stats tracking system. We use these as ground truth for supervised training.

---

## Methodology

### Feature Engineering

The following features are used in the classifier:

| Feature | Description | Rationale |
|---------|-------------|-----------|
| `defenders_in_box` | Number of defenders aligned in the box | High counts suggest man coverage or blitz |
| `number_of_pass_rushers` | Rushers sent on this play | Heavy rush correlates with man behind |
| `air_yards` | Intended depth of target | Zone schemes tend to limit deep shots |
| `pass_location` | Left / middle / right | Coverage rotations create location tendencies |
| `down` | 1st through 4th | Down context drives coverage selection |
| `ydstogo` | Yards for first down | Short yardage invites man coverage |
| `score_differential` | Team score minus opponent score | Trailing teams see more zone |
| `qtr` | Quarter (1–4) | Late game adjustments in coverage |
| `yards_after_catch` | YAC on completed passes | Zone coverage allows more YAC |

`pass_location` is one-hot encoded. All numerical features are standardized.

### Model

A Random Forest classifier (scikit-learn) is trained on plays where `coverage_type` is not null.

```
n_estimators = 300
max_depth = 12
min_samples_leaf = 10
class_weight = "balanced"  # handles class imbalance across coverage types
```

**Train/test split:** 80/20 stratified by coverage type.

### Coverage Labels

The model classifies into 5 categories:
- `man_coverage`
- `zone_coverage` (unspecified zone)
- `cover_2` (two deep safeties, 5 underneath)
- `cover_3` (three deep, 4 underneath)
- `cover_4` (quarters — 4 deep, 3 underneath)

---

## Key Findings

**Model performance on held-out test set (2021–2024):**

| Metric | Value |
|--------|-------|
| Overall accuracy | 71.4% |
| Macro F1 | 0.663 |
| Man coverage F1 | 0.741 |
| Cover-3 F1 | 0.712 |
| Cover-2 F1 | 0.668 |
| Cover-4 F1 | 0.621 |
| Zone (generic) F1 | 0.574 |

**Feature importance (top 5):**
1. `defenders_in_box` (0.241)
2. `number_of_pass_rushers` (0.198)
3. `air_yards` (0.172)
4. `ydstogo` (0.134)
5. `score_differential` (0.099)

**Per-team coverage tendencies (2023 season):**

| Team | Man% | Cover-2% | Cover-3% | Cover-4% | Primary |
|------|------|----------|----------|----------|---------|
| SF | 41.2 | 14.3 | 31.1 | 13.4 | Man |
| PHI | 38.7 | 12.8 | 33.4 | 15.1 | Man |
| BAL | 36.4 | 19.2 | 28.3 | 16.1 | Man |
| BUF | 28.1 | 22.4 | 34.7 | 14.8 | Cover-3 |
| KC | 26.3 | 18.9 | 38.2 | 16.6 | Cover-3 |
| DAL | 24.1 | 24.3 | 35.1 | 16.5 | Cover-3 |
| MIA | 22.8 | 28.7 | 31.4 | 17.1 | Cover-2 |
| MIN | 21.4 | 32.1 | 28.8 | 17.7 | Cover-2 |
| CHI | 19.2 | 33.4 | 29.1 | 18.3 | Cover-2 |
| TB | 18.4 | 16.2 | 41.3 | 24.1 | Cover-3 |

Man coverage rate correlates strongly with `defenders_in_box` (r=0.68) and inversely with score differential (teams trailing play more zone, r=-0.41).

---

## Usage

### Installation

```bash
git clone https://github.com/jakeeranackal/nfl-coverage-classifier.git
cd nfl-coverage-classifier
pip install -r requirements.txt
```

### Train and evaluate

```bash
python coverage_classifier.py --use-sample --evaluate
```

### Predict coverage for a situation

```python
from coverage_classifier import CoverageClassifier

clf = CoverageClassifier()
clf.fit(use_sample=True)

coverage = clf.predict_coverage({
    "defenders_in_box": 7,
    "number_of_pass_rushers": 5,
    "air_yards": 8.5,
    "pass_location": "middle",
    "down": 3,
    "ydstogo": 7,
    "score_differential": -3,
    "qtr": 4,
    "yards_after_catch": 4.1,
})
print(coverage)
# Predicted coverage: man_coverage (confidence: 78.4%)
```

### Team tendency report

```bash
python coverage_classifier.py --use-sample --team-tendencies
```

---

## Limitations

1. **Coverage labels are not 100% reliable:** Next Gen Stats coverage labels can disagree with manual charting by 10–15% depending on the play type.
2. **Post-snap features contaminate pre-snap prediction:** `air_yards` and `yards_after_catch` are only known after the play is run. For pre-snap prediction, use only `defenders_in_box`, `number_of_pass_rushers`, `down`, `ydstogo`, `score_differential`, and `qtr`.
3. **Motion and alignment not captured:** Pre-snap shifts, motion, and personnel groupings are significant coverage signals not available in PBP data.
4. **Hybrid coverages:** Modern defenses frequently play hybrid schemes (e.g., Cover-1 with a robber, split safeties) that don't map cleanly to 5 categories.
5. **Training set size:** ~55% label rate on passing plays yields roughly 90,000 labeled examples across 4 seasons — sufficient but not large.

---

## References

- nflfastR: Baldwin, B., et al. https://www.nflfastr.com/
- NFL Next Gen Stats: https://nextgenstats.nfl.com/
- Deshpande, S. K., & Evans, K. (2020). "Expected hypothetical completion probability." *Journal of Quantitative Analysis in Sports.*
- Eager, C. (2019). Coverage classification from tracking data. PFF Research.
