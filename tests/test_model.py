"""Tier 1 (local, sin Spark): pruebas del modelo Isolation Forest."""

import numpy as np
import pandas as pd

from fraud_detector.ml import model as m

FEATURES = ["a", "b", "c"]


def _dataset() -> pd.DataFrame:
    rng = np.random.RandomState(0)
    normal = pd.DataFrame(rng.normal(0, 1, size=(200, 3)), columns=FEATURES)
    outliers = pd.DataFrame(rng.normal(25, 1, size=(10, 3)), columns=FEATURES)
    df = pd.concat([normal, outliers], ignore_index=True)
    df["is_fraud"] = [0] * 200 + [1] * 10
    return df


def test_score_adds_expected_columns():
    df = _dataset()
    model = m.train_isolation_forest(df, FEATURES, contamination=0.05)
    scored = m.score(model, df, FEATURES)
    assert "anomaly_score" in scored.columns
    assert "is_anomaly" in scored.columns


def test_scoring_is_deterministic_with_same_seed():
    df = _dataset()
    s1 = m.score(m.train_isolation_forest(df, FEATURES, random_state=7), df, FEATURES)
    s2 = m.score(m.train_isolation_forest(df, FEATURES, random_state=7), df, FEATURES)
    np.testing.assert_array_almost_equal(
        s1["anomaly_score"].values, s2["anomaly_score"].values
    )


def test_is_anomaly_is_binary():
    df = _dataset()
    model = m.train_isolation_forest(df, FEATURES, contamination=0.05)
    scored = m.score(model, df, FEATURES)
    assert set(scored["is_anomaly"].unique()).issubset({0, 1})


def test_score_does_not_require_label():
    df = _dataset().drop(columns=["is_fraud"])
    model = m.train_isolation_forest(df, FEATURES)
    scored = m.score(model, df, FEATURES)
    assert "anomaly_score" in scored.columns


def test_outliers_get_higher_scores_on_average():
    df = _dataset()
    model = m.train_isolation_forest(df, FEATURES, contamination=0.05)
    scored = m.score(model, df, FEATURES)
    mean_outlier = scored.loc[scored["is_fraud"] == 1, "anomaly_score"].mean()
    mean_normal = scored.loc[scored["is_fraud"] == 0, "anomaly_score"].mean()
    assert mean_outlier > mean_normal


def test_evaluate_returns_metric_keys():
    df = _dataset()
    model = m.train_isolation_forest(df, FEATURES, contamination=0.05)
    scored = m.score(model, df, FEATURES)
    metrics = m.evaluate(scored)
    assert set(metrics.keys()) == {"precision", "recall", "f1"}
