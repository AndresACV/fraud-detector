"""Job Bronze: lee el CSV crudo desde el Volume y lo materializa como tabla Delta.

Entrypoint delgado: hace E/S y orquesta la transformacion pura de `transformations.bronze`.
Se ejecuta como job serverless: `databricks bundle run fraud_pipeline`.
"""

import sys

# El bundle pasa como primer parametro la raiz `src/` sincronizada al workspace,
# para poder importar el paquete `fraud_detector` (en serverless no existe __file__).
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])

from pyspark.sql import SparkSession

from fraud_detector import config
from fraud_detector.transformations.bronze import RAW_SCHEMA, add_ingestion_metadata


def main() -> None:
    spark = SparkSession.builder.getOrCreate()

    source_path = f"{config.RAW_VOLUME_PATH}/{config.RAW_CSV_NAME}"
    raw = spark.read.csv(source_path, header=True, schema=RAW_SCHEMA)

    bronze = add_ingestion_metadata(raw, source_file=source_path)
    bronze.write.mode("overwrite").saveAsTable(config.BRONZE_TABLE)

    # Validaciones Tier 3: el run falla si algo esta mal.
    written = spark.table(config.BRONZE_TABLE)
    row_count = written.count()
    assert row_count > 0, "Bronze quedo vacio: revisar el CSV de origen"
    assert "_ingestion_timestamp" in written.columns, "Falta metadata de ingesta"

    print(f"[bronze] filas escritas en {config.BRONZE_TABLE}: {row_count}")


if __name__ == "__main__":
    main()
