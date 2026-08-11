"""Job Export: genera una muestra Parquet de `gold.scored` para la app Streamlit.

La app debe ser ligera y portable, asi que exportamos una muestra estratificada
(todas las transacciones de fraude + una muestra de las legitimas) a un Parquet en el Volume.
"""

import sys

# El bundle pasa la raiz `src/` como primer parametro (en serverless no existe __file__).
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from fraud_detector import config

# Cuantas transacciones legitimas incluir en la muestra (el fraude se incluye completo).
SAMPLE_NONFRAUD = 60000


def main() -> None:
    spark = SparkSession.builder.getOrCreate()

    scored = spark.table(config.GOLD_SCORED_TABLE)
    fraud = scored.filter(F.col("is_fraud") == 1)
    nonfraud = scored.filter(F.col("is_fraud") == 0)

    total_nonfraud = nonfraud.count()
    fraction = min(1.0, SAMPLE_NONFRAUD / max(total_nonfraud, 1))
    nonfraud_sample = nonfraud.sample(withReplacement=False, fraction=fraction, seed=42)

    sample = fraud.unionByName(nonfraud_sample)
    pdf = sample.toPandas()

    target = f"{config.EXPORT_VOLUME_PATH}/{config.EXPORT_PARQUET_NAME}"
    pdf.to_parquet(target, index=False)

    assert len(pdf) > 0, "La muestra quedo vacia"
    print(f"[export] {len(pdf)} filas ({fraud.count()} fraude) -> {target}")


if __name__ == "__main__":
    main()
