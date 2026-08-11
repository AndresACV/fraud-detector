"""Capa Silver: limpieza y estandarizacion de las transacciones.

Transformacion pura (DataFrame -> DataFrame). Recibe la salida cruda de Bronze
(nombres originales de PaySim) y produce datos confiables en snake_case.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Nombres originales de PaySim -> snake_case.
RENAME_MAP = {
    "nameOrig": "name_orig",
    "oldbalanceOrg": "old_balance_orig",
    "newbalanceOrig": "new_balance_orig",
    "nameDest": "name_dest",
    "oldbalanceDest": "old_balance_dest",
    "newbalanceDest": "new_balance_dest",
    "isFraud": "is_fraud",
    "isFlaggedFraud": "is_flagged_fraud",
}


def rename_columns(df: DataFrame) -> DataFrame:
    """Renombra a snake_case las columnas conocidas de PaySim."""
    for old, new in RENAME_MAP.items():
        if old in df.columns:
            df = df.withColumnRenamed(old, new)
    return df


def standardize_type(df: DataFrame) -> DataFrame:
    """Normaliza `type` a MAYUSCULAS con guiones bajos (ej. 'cash-out' -> 'CASH_OUT')."""
    return df.withColumn("type", F.upper(F.regexp_replace(F.col("type"), "-", "_")))


def add_merchant_flag(df: DataFrame) -> DataFrame:
    """Marca destinos que son comercios (su id empieza con 'M')."""
    return df.withColumn("is_merchant_dest", F.col("name_dest").startswith("M"))


def filter_valid(df: DataFrame) -> DataFrame:
    """Descarta filas con montos negativos o campos clave nulos."""
    return df.filter(
        (F.col("amount") >= 0)
        & F.col("type").isNotNull()
        & F.col("amount").isNotNull()
        & F.col("step").isNotNull()
    )


def deduplicate(df: DataFrame) -> DataFrame:
    """Elimina duplicados exactos ignorando columnas de metadata (prefijo '_')."""
    business_cols = [c for c in df.columns if not c.startswith("_")]
    return df.dropDuplicates(business_cols)


def clean_transactions(df: DataFrame) -> DataFrame:
    """Pipeline de limpieza Silver completo."""
    df = rename_columns(df)
    df = standardize_type(df)
    df = add_merchant_flag(df)
    df = filter_valid(df)
    df = deduplicate(df)
    return df
