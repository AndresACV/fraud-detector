"""Tier 1 (local, sin Spark): pruebas de la ingesta con mocks."""

from unittest.mock import MagicMock

import pytest

from fraud_detector import config
from fraud_detector.ingestion import kaggle_loader


def test_resolve_credentials_maps_api_token_to_key():
    env = {"KAGGLE_USERNAME": "andrscalvovargas", "KAGGLE_API_TOKEN": "secreto"}
    creds = kaggle_loader.resolve_credentials(env)
    assert creds == {"KAGGLE_USERNAME": "andrscalvovargas", "KAGGLE_KEY": "secreto"}


def test_resolve_credentials_prefers_explicit_key():
    env = {"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k", "KAGGLE_API_TOKEN": "otro"}
    assert kaggle_loader.resolve_credentials(env)["KAGGLE_KEY"] == "k"


def test_resolve_credentials_requires_username():
    with pytest.raises(ValueError):
        kaggle_loader.resolve_credentials({"KAGGLE_API_TOKEN": "x"})


def test_resolve_credentials_requires_key():
    with pytest.raises(ValueError):
        kaggle_loader.resolve_credentials({"KAGGLE_USERNAME": "u"})


def test_download_is_idempotent_when_csv_exists(tmp_path):
    (tmp_path / config.RAW_CSV_NAME).write_text("dummy")
    downloader = MagicMock()
    result = kaggle_loader.download_paysim(tmp_path, downloader=downloader)
    downloader.assert_not_called()
    assert result == tmp_path / config.RAW_CSV_NAME


def test_download_calls_downloader_when_missing(tmp_path):
    downloader = MagicMock()
    result = kaggle_loader.download_paysim(tmp_path, downloader=downloader)
    downloader.assert_called_once_with(config.KAGGLE_DATASET, str(tmp_path))
    assert result == tmp_path / config.RAW_CSV_NAME


def test_upload_builds_correct_cli_command(tmp_path):
    csv = tmp_path / config.RAW_CSV_NAME
    runner = MagicMock()
    target = kaggle_loader.upload_to_volume(csv, runner=runner, profile="fraud-detector")

    expected_target = f"dbfs:{config.RAW_VOLUME_PATH}/{config.RAW_CSV_NAME}"
    assert target == expected_target
    cmd = runner.call_args.args[0]
    assert cmd[:3] == ["databricks", "fs", "cp"]
    assert expected_target in cmd
    assert "--overwrite" in cmd
