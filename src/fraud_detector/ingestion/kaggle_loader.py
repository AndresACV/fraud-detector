"""Ingesta de PaySim desde Kaggle hacia el Volume (Opcion A: bootstrap local).

La logica de decision (credenciales, idempotencia, rutas) se aisla en funciones puras
que reciben inyectado el `downloader` / `runner` real, para poder probarlas con mocks
sin descargar de Kaggle ni tocar Databricks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Sequence

from fraud_detector import config


def resolve_credentials(env: Mapping[str, str]) -> dict[str, str]:
    """Normaliza credenciales de Kaggle al formato que espera la libreria `kaggle`.

    Acepta `KAGGLE_KEY` o, en su defecto, nuestro `KAGGLE_API_TOKEN`.
    """
    username = env.get("KAGGLE_USERNAME")
    key = env.get("KAGGLE_KEY") or env.get("KAGGLE_API_TOKEN")
    if not username:
        raise ValueError("Falta KAGGLE_USERNAME en el entorno (.env)")
    if not key:
        raise ValueError("Falta KAGGLE_KEY o KAGGLE_API_TOKEN en el entorno (.env)")
    return {"KAGGLE_USERNAME": username, "KAGGLE_KEY": key}


def local_csv_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / config.RAW_CSV_NAME


def volume_target_path() -> str:
    """Ruta destino dentro del Volume de Unity Catalog."""
    return f"{config.RAW_VOLUME_PATH}/{config.RAW_CSV_NAME}"


def download_paysim(
    data_dir: str | Path,
    downloader: Callable[[str, str], None],
) -> Path:
    """Descarga PaySim solo si el CSV local no existe (idempotente)."""
    data_dir = Path(data_dir)
    csv_path = local_csv_path(data_dir)
    if csv_path.exists():
        return csv_path
    data_dir.mkdir(parents=True, exist_ok=True)
    downloader(config.KAGGLE_DATASET, str(data_dir))
    return csv_path


def upload_to_volume(
    csv_path: str | Path,
    runner: Callable[[Sequence[str]], int],
    profile: str = "fraud-detector",
) -> str:
    """Sube el CSV al Volume usando el CLI de Databricks (via `runner` inyectable)."""
    target = f"dbfs:{volume_target_path()}"
    runner(
        ["databricks", "fs", "cp", str(csv_path), target, "--overwrite", "-p", profile]
    )
    return target
