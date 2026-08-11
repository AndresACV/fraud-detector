"""Bootstrap de datos: descarga PaySim de Kaggle y lo sube al Volume.

Uso (local, con el venv):
    python scripts/bootstrap_data.py

Requiere en `.env`: KAGGLE_USERNAME y KAGGLE_API_TOKEN, y el perfil `fraud-detector`
del CLI de Databricks ya autenticado. El Volume debe existir (correr antes `fraud_setup`).
"""

import os
import pathlib
import subprocess
import sys

# Permite ejecutar el script directamente importando el paquete desde `src/`.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv

from fraud_detector.ingestion import kaggle_loader

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data"


def _kaggle_downloader(dataset: str, dest_dir: str) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset, path=dest_dir, unzip=True)


def _cli_runner(cmd) -> int:
    return subprocess.run(list(cmd), check=True).returncode


def main() -> None:
    load_dotenv()
    creds = kaggle_loader.resolve_credentials(os.environ)
    os.environ.update(creds)  # la libreria `kaggle` lee KAGGLE_USERNAME / KAGGLE_KEY

    print("[bootstrap] descargando PaySim desde Kaggle (puede tardar)...")
    csv = kaggle_loader.download_paysim(DATA_DIR, downloader=_kaggle_downloader)
    print(f"[bootstrap] CSV local listo: {csv} ({csv.stat().st_size / 1e6:.1f} MB)")

    print("[bootstrap] subiendo al Volume de Databricks...")
    target = kaggle_loader.upload_to_volume(csv, runner=_cli_runner)
    print(f"[bootstrap] subido a {target}")


if __name__ == "__main__":
    main()
