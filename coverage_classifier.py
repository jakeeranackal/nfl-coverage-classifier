"""
NFL Coverage Scheme Classifier
================================
Classifies defensive coverage (man, cover-2, cover-3, cover-4) from
nflfastR play-by-play features using a Random Forest classifier.

Usage:
    python coverage_classifier.py                # fetches live data
    python coverage_classifier.py --use-sample   # runs on data/sample_pbp.csv
"""

import argparse
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

SEASONS = [2021, 2022, 2023, 2024]

COVERAGE_LABELS = {
    "man_coverage": "Man Coverage",
    "cover_2_zone": "Cover-2 Zone",
    "cover_3_zone": "Cover-3 Zone",
    "cover_4_quarters": "Cover-4 / Quarters",
}

FEATURES = [
    "number_of_pass_rushers",
    "defenders_in_box",
    "air_yards",
    "yards_after_catch",
    "complete_pass",
    "interception",
    "pass_location",   # encoded: left=0, middle=1, right=2
    "score_differential",
    "half_seconds_remaining",
    "down",
    "ydstogo",
    "yardline_100",
    "shotgun",
    "no_huddle",
    "qb_dropback",
]


@dataclass
class CoverageResult:
    play_id: str
    predicted_coverage: str
    confidence: float
    feature_importances: dict


def load_data(use_sample: bool = False) -> pd.DataFrame:
    if use_sample:
        path = "data/sample_pbp.csv"
        print(f"Loading sample data from {path}...")
        return pd.read_csv(path, low_memory=False)

    try:
        import nfl_data_py as nfl
    except ImportError:
        raise SystemExit("Install nfl_data_py: pip install nfl_data_py")

    print(f"Fetching play-by-play for seasons {SEASONS}...")
    df = nfl.import_pbp_data(SEASONS, downcast=True)
    df.to_csv("data/sample_pbp.csv", index=False)
    return df


def encode_pass_location(df: pd.DataFrame) -> pd.DataFrame:
    loc_map = {"left": 0, "middle": 1, "right": 2}
    df = df.copy()
    df["pass_location"] = df["pass_location"].map(loc_map).fillna(1)
    return df


def build_proxy_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Coverage labels are not directly available in public PBP data.
    Use observable proxies to infer likely coverage:
      - High box count + low pass rushers → likely man coverage
      - Low box count + middle-heavy completions → cover-2 zone
      - Outside-heavy completions at 10-15 yards → cover-3
      - Deep completions split wide → cover-4
    This is a proxy labeling approach; real labels require tracking data.
    """
    df = df.copy()
    conditions = [
        (df["defenders_in_box"] >= 7) & (df["number_of_pass_rushers"] <= 4),
        (df["defenders_in_box"] <= 5) & (df["pass_location"] == 1),
        (df["air_yards"].between(8, 18)) & (df["pass_location"] != 1),
    ]
    choices = ["man_coverage", "cover_2_zone", "cover_3_zone"]
    df["coverage_label"] = np.select(conditions, choices, default="cover_4_quarters")
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df[df["play_type"] == "pass"].copy()
    df = df.dropna(subset=["number_of_pass_rushers", "defenders_in_box", "air_yards"])
    df = encode_pass_location(df)
    df = build_proxy_labels(df)

    available = [f for f in FEATURES if f in df.columns]
    X = df[available].fillna(0)
    y = df["coverage_label"]
    return X, y


class CoverageClassifier:
    def __init__(self, n_estimators: int = 200, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=10,
            min_samples_leaf=50,
            random_state=random_state,
            n_jobs=-1,
        )
        self.encoder = LabelEncoder()
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.feature_names = list(X.columns)
        y_enc = self.encoder.fit_transform(y)
        self.model.fit(X, y_enc)

    def predict(self, X: pd.DataFrame) -> list[CoverageResult]:
        probs = self.model.predict_proba(X)
        preds = self.model.predict(X)
        importances = dict(zip(self.feature_names, self.model.feature_importances_))
        results = []
        for i, (pred, prob_row) in enumerate(zip(preds, probs)):
            results.append(CoverageResult(
                play_id=str(i),
                predicted_coverage=self.encoder.inverse_transform([pred])[0],
                confidence=float(prob_row.max()),
                feature_importances=importances,
            ))
        return results

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> None:
        y_enc = self.encoder.transform(y)
        preds = self.model.predict(X)
        print(classification_report(
            y_enc, preds,
            target_names=self.encoder.classes_,
            zero_division=0,
        ))
        print("\nTop 5 feature importances:")
        importances = dict(zip(self.feature_names, self.model.feature_importances_))
        for feat, imp in sorted(importances.items(), key=lambda x: -x[1])[:5]:
            print(f"  {feat:<35} {imp:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-sample", action="store_true")
    args = parser.parse_args()

    df = load_data(use_sample=args.use_sample)
    X, y = prepare_features(df)
    print(f"Dataset: {len(X):,} pass plays | Coverage distribution:\n{y.value_counts()}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = CoverageClassifier()
    clf.fit(X_train, y_train)

    print("Test set evaluation:")
    clf.evaluate(X_test, y_test)


if __name__ == "__main__":
    main()
