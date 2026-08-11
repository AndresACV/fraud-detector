"""Tier 2 (Databricks): pruebas de la transformacion Gold."""

import pytest

pytest.importorskip("pyspark")

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from fraud_detector.transformations.gold import (
    FEATURE_COLUMNS,
    add_amount_log,
    add_balance_errors,
    add_type_flag,
    build_features,
    filter_fraud_prone,
)

pytestmark = pytest.mark.spark

SILVER_LIKE = StructType(
    [
        StructField("type", StringType()),
        StructField("amount", DoubleType()),
        StructField("old_balance_orig", DoubleType()),
        StructField("new_balance_orig", DoubleType()),
        StructField("old_balance_dest", DoubleType()),
        StructField("new_balance_dest", DoubleType()),
        StructField("is_fraud", IntegerType()),
    ]
)


def _silver(spark, rows):
    return spark.createDataFrame(rows, schema=SILVER_LIKE)


def test_filter_keeps_only_fraud_prone(spark):
    df = _silver(
        spark,
        [
            ("PAYMENT", 10.0, 10.0, 0.0, 0.0, 0.0, 0),
            ("TRANSFER", 10.0, 10.0, 0.0, 0.0, 10.0, 1),
            ("CASH_OUT", 10.0, 10.0, 0.0, 5.0, 0.0, 1),
        ],
    )
    types = {r["type"] for r in filter_fraud_prone(df).collect()}
    assert types == {"TRANSFER", "CASH_OUT"}


def test_error_balance_orig_detects_inconsistency(spark):
    # Transferencia de 100 donde el saldo origen NO baja: error = 500 + 100 - 500 = 100.
    df = _silver(spark, [("TRANSFER", 100.0, 500.0, 500.0, 0.0, 100.0, 1)])
    row = add_balance_errors(df).collect()[0]
    assert row["error_balance_orig"] == 100.0


def test_amount_log_is_log1p(spark):
    import math

    df = _silver(spark, [("TRANSFER", 99.0, 99.0, 0.0, 0.0, 99.0, 0)])
    row = add_amount_log(df).collect()[0]
    assert abs(row["amount_log"] - math.log1p(99.0)) < 1e-9


def test_is_transfer_flag(spark):
    df = _silver(
        spark,
        [
            ("TRANSFER", 10.0, 10.0, 0.0, 0.0, 10.0, 0),
            ("CASH_OUT", 10.0, 10.0, 0.0, 5.0, 0.0, 0),
        ],
    )
    result = {r["type"]: r["is_transfer"] for r in add_type_flag(df).collect()}
    assert result["TRANSFER"] == 1
    assert result["CASH_OUT"] == 0


def test_build_features_produces_feature_columns(spark):
    df = _silver(spark, [("TRANSFER", 100.0, 500.0, 400.0, 0.0, 100.0, 1)])
    result = build_features(df)
    for col in FEATURE_COLUMNS:
        assert col in result.columns


def test_label_retained_but_not_a_feature(spark):
    df = _silver(spark, [("CASH_OUT", 100.0, 100.0, 0.0, 5.0, 0.0, 1)])
    result = build_features(df)
    assert "is_fraud" in result.columns
    assert "is_fraud" not in FEATURE_COLUMNS
