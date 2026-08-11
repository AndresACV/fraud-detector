"""Configuracion central: catalogo, schemas, rutas y constantes del dominio.

Un unico lugar para los nombres de Unity Catalog evita strings magicos dispersos
por el codigo y facilita cambiarlos (p. ej. si Free Edition restringe crear catalogos).
"""

from __future__ import annotations

# --- Unity Catalog ---
CATALOG = "fraud_detector"

RAW_SCHEMA = "raw"
BRONZE_SCHEMA = "bronze"
SILVER_SCHEMA = "silver"
GOLD_SCHEMA = "gold"

# --- Volume de aterrizaje del dataset crudo ---
RAW_VOLUME = "landing"
RAW_VOLUME_PATH = f"/Volumes/{CATALOG}/{RAW_SCHEMA}/{RAW_VOLUME}"

# Nombre del CSV dentro del zip de Kaggle (dataset ealaxi/paysim1).
KAGGLE_DATASET = "ealaxi/paysim1"
RAW_CSV_NAME = "PS_20174392719_1491204439457_log.csv"

# --- Tablas Delta ---
BRONZE_TABLE = f"{CATALOG}.{BRONZE_SCHEMA}.transactions"
SILVER_TABLE = f"{CATALOG}.{SILVER_SCHEMA}.transactions"
GOLD_FEATURES_TABLE = f"{CATALOG}.{GOLD_SCHEMA}.features"
GOLD_SCORED_TABLE = f"{CATALOG}.{GOLD_SCHEMA}.scored"

# --- Export para la app Streamlit ---
EXPORT_VOLUME = "exports"
EXPORT_VOLUME_PATH = f"/Volumes/{CATALOG}/{GOLD_SCHEMA}/{EXPORT_VOLUME}"
EXPORT_PARQUET_NAME = "scored_sample.parquet"

# --- Dominio ---
# El fraude en PaySim solo ocurre en estos dos tipos de transaccion.
FRAUD_PRONE_TYPES = ("TRANSFER", "CASH_OUT")
