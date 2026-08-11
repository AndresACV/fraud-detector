"""Job Gold: lee la tabla Silver, construye features y las materializa para el modelo."""

import sys

# El bundle pasa la raiz `src/` como primer parametro (en serverless no existe __file__).
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])

from pyspark.sql import SparkSession

from fraud_detector import config
from fraud_detector.transformations.gold import FEATURE_COLUMNS, build_features


def main() -> None:
    spark = SparkSession.builder.getOrCreate()

    silver = spark.table(config.SILVER_TABLE)
    features = build_features(silver)
    features.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
        config.GOLD_FEATURES_TABLE
    )

    written = spark.table(config.GOLD_FEATURES_TABLE)
    row_count = written.count()
    assert row_count > 0, "Gold quedo vacio"
    for col in FEATURE_COLUMNS:
        assert col in written.columns, f"Falta la feature {col}"

    print(f"[gold] filas escritas en {config.GOLD_FEATURES_TABLE}: {row_count}")


if __name__ == "__main__":
    main()
