"""Tier 2 (Databricks): pruebas de la transformacion Silver."""

import pytest

pytest.importorskip("pyspark")

from fraud_detector.transformations.silver import (
    add_merchant_flag,
    clean_transactions,
    deduplicate,
    filter_valid,
    rename_columns,
    standardize_type,
)
from fraud_detector.transformations.bronze import RAW_SCHEMA

pytestmark = pytest.mark.spark


def _raw(spark, rows):
    return spark.createDataFrame(rows, schema=RAW_SCHEMA)


def test_rename_to_snake_case(spark):
    df = _raw(spark, [(1, "PAYMENT", 100.0, "C1", 200.0, 100.0, "M1", 0.0, 0.0, 0, 0)])
    result = rename_columns(df)
    for col in ("name_orig", "old_balance_orig", "new_balance_orig", "is_fraud"):
        assert col in result.columns
    assert "nameOrig" not in result.columns


def test_standardize_type_uppercases_and_replaces_dash(spark):
    df = _raw(spark, [(1, "cash-out", 100.0, "C1", 200.0, 100.0, "C2", 0.0, 100.0, 0, 0)])
    result = standardize_type(df)
    assert result.collect()[0]["type"] == "CASH_OUT"


def test_merchant_flag(spark):
    df = rename_columns(
        _raw(
            spark,
            [
                (1, "PAYMENT", 100.0, "C1", 200.0, 100.0, "M99", 0.0, 0.0, 0, 0),
                (1, "TRANSFER", 100.0, "C1", 200.0, 100.0, "C42", 0.0, 100.0, 0, 0),
            ],
        )
    )
    result = {r["name_dest"]: r["is_merchant_dest"] for r in add_merchant_flag(df).collect()}
    assert result["M99"] is True
    assert result["C42"] is False


def test_filter_drops_negative_amount(spark):
    df = _raw(
        spark,
        [
            (1, "PAYMENT", 100.0, "C1", 200.0, 100.0, "M1", 0.0, 0.0, 0, 0),
            (1, "PAYMENT", -5.0, "C1", 200.0, 100.0, "M1", 0.0, 0.0, 0, 0),
        ],
    )
    assert filter_valid(df).count() == 1


def test_deduplicate_removes_exact_duplicates(spark):
    row = (1, "PAYMENT", 100.0, "C1", 200.0, 100.0, "M1", 0.0, 0.0, 0, 0)
    df = rename_columns(_raw(spark, [row, row]))
    assert deduplicate(df).count() == 1


def test_clean_transactions_end_to_end(spark):
    df = _raw(
        spark,
        [
            (1, "cash-out", 500.0, "C2", 500.0, 0.0, "C3", 0.0, 500.0, 1, 0),
            (1, "PAYMENT", -1.0, "C1", 200.0, 100.0, "M1", 0.0, 0.0, 0, 0),
        ],
    )
    result = clean_transactions(df)
    rows = result.collect()
    assert result.count() == 1
    assert rows[0]["type"] == "CASH_OUT"
    assert "is_merchant_dest" in result.columns
    assert "is_fraud" in result.columns
