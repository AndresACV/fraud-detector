"""Modelo de deteccion de anomalias (Isolation Forest) sobre las features Gold.

Logica pura de sklearn/pandas: testeable en local sin Spark ni Java.
El modelo NO ve `is_fraud` al entrenar; esa etiqueta solo se usa para evaluar.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from sklearn.ensemble import IsolationForest


def train_isolation_forest(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    contamination: float = 0.01,
    n_estimators: int = 100,
    random_state: int = 42,
) -> IsolationForest:
    """Entrena un Isolation Forest sobre las features (sin la etiqueta)."""
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(df[list(feature_columns)])
    return model


def score(
    model: IsolationForest,
    df: pd.DataFrame,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Agrega `anomaly_score` (mayor = mas anomalo) e `is_anomaly` (0/1)."""
    features = df[list(feature_columns)]
    result = df.copy()
    # score_samples: mayor = mas normal; invertimos para que mayor = mas anomalo.
    result["anomaly_score"] = -model.score_samples(features)
    result["is_anomaly"] = (model.predict(features) == -1).astype(int)
    return result


def evaluate(
    scored_df: pd.DataFrame,
    label_col: str = "is_fraud",
    pred_col: str = "is_anomaly",
) -> dict[str, float]:
    """Compara la deteccion contra la etiqueta real (solo para medir, no para entrenar)."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    y_true = scored_df[label_col]
    y_pred = scored_df[pred_col]
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
