"""Tier 1 (local, sin Spark): valida que la config del proyecto es coherente."""

from fraud_detector import config


def test_table_names_use_catalog_and_schemas():
    assert config.BRONZE_TABLE == "fraud_detector.bronze.transactions"
    assert config.SILVER_TABLE == "fraud_detector.silver.transactions"
    assert config.GOLD_FEATURES_TABLE == "fraud_detector.gold.features"
    assert config.GOLD_SCORED_TABLE == "fraud_detector.gold.scored"


def test_raw_volume_path_is_well_formed():
    assert config.RAW_VOLUME_PATH == "/Volumes/fraud_detector/raw/landing"


def test_fraud_prone_types():
    assert set(config.FRAUD_PRONE_TYPES) == {"TRANSFER", "CASH_OUT"}
