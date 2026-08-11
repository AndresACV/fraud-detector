"""Tier 2 (Databricks): pruebas de la transformacion Bronze.

Se saltan en local (sin pyspark) via importorskip y se ejecutan en el cluster con `-m spark`.
"""

import pytest

pytest.importorskip("pyspark")

from fraud_detector.transformations.bronze import RAW_SCHEMA, add_ingestion_metadata

pytestmark = pytest.mark.spark


def _sample_raw(spark):
    data = [
        (1, "PAYMENT", 100.0, "C1", 200.0, 100.0, "M1", 0.0, 0.0, 0, 0),
        (1, "TRANSFER", 500.0, "C2", 500.0, 0.0, "C3", 0.0, 500.0, 1, 0),
    ]
    return spark.createDataFrame(data, schema=RAW_SCHEMA)


def test_adds_metadata_columns(spark):
    result = add_ingestion_metadata(_sample_raw(spark), source_file="paysim.csv")
    assert "_ingestion_timestamp" in result.columns
    assert "_source_file" in result.columns


def test_source_file_value_is_constant(spark):
    result = add_ingestion_metadata(_sample_raw(spark), source_file="paysim.csv")
    sources = {row["_source_file"] for row in result.collect()}
    assert sources == {"paysim.csv"}


def test_row_count_is_preserved(spark):
    raw = _sample_raw(spark)
    result = add_ingestion_metadata(raw, source_file="paysim.csv")
    assert result.count() == raw.count()


def test_raw_columns_are_untouched(spark):
    result = add_ingestion_metadata(_sample_raw(spark), source_file="paysim.csv")
    for col in RAW_SCHEMA.fieldNames():
        assert col in result.columns
