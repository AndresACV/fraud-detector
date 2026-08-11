"""Capa Gold: features listas para el modelo de deteccion de anomalias.

Transformacion pura (DataFrame -> DataFrame). Recibe la salida limpia de Silver.
La etiqueta `is_fraud` se conserva SOLO como referencia de evaluacion, nunca como feature.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from fraud_detector.config import FRAUD_PRONE_TYPES

# Columnas numericas que consumira el modelo (no incluye la etiqueta).
FEATURE_COLUMNS = [
    "amount",
    "old_balance_orig",
    "new_balance_orig",
    "old_balance_dest",
    "new_balance_dest",
    "error_balance_orig",
    "error_balance_dest",
    "amount_log",
    "is_transfer",
]


def filter_fraud_prone(df: DataFrame) -> DataFrame:
    """Conserva solo los tipos donde ocurre fraude en PaySim (TRANSFER, CASH_OUT)."""
    return df.filter(F.col("type").isin(list(FRAUD_PRONE_TYPES)))


def add_balance_errors(df: DataFrame) -> DataFrame:
    """Inconsistencias de saldo: senal clasica de fraude."""
    return df.withColumn(
        "error_balance_orig",
        F.col("new_balance_orig") + F.col("amount") - F.col("old_balance_orig"),
    ).withColumn(
        "error_balance_dest",
        F.col("old_balance_dest") + F.col("amount") - F.col("new_balance_dest"),
    )


def add_amount_log(df: DataFrame) -> DataFrame:
    """log(1 + amount) para suavizar la cola larga de montos."""
    return df.withColumn("amount_log", F.log1p(F.col("amount")))


def add_type_flag(df: DataFrame) -> DataFrame:
    """Codifica el tipo como bandera binaria (solo quedan TRANSFER/CASH_OUT)."""
    return df.withColumn("is_transfer", (F.col("type") == "TRANSFER").cast("int"))


def build_features(df: DataFrame) -> DataFrame:
    """Pipeline de feature engineering Gold completo."""
    df = filter_fraud_prone(df)
    df = add_balance_errors(df)
    df = add_amount_log(df)
    df = add_type_flag(df)
    return df
