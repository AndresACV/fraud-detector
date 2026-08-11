"""Job Silver: lee la tabla Bronze, la limpia y la materializa como tabla Delta."""

import sys

# El bundle pasa la raiz `src/` como primer parametro (en serverless no existe __file__).
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])

from pyspark.sql import SparkSession

from fraud_detector import config
from fraud_detector.transformations.silver import clean_transactions


def main() -> None:
    spark = SparkSession.builder.getOrCreate()

    bronze = spark.table(config.BRONZE_TABLE)
    silver = clean_transactions(bronze)
    silver.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
        config.SILVER_TABLE
    )

    written = spark.table(config.SILVER_TABLE)
    row_count = written.count()
    assert row_count > 0, "Silver quedo vacio"
    assert "is_merchant_dest" in written.columns, "Falta la bandera de comercio"

    print(f"[silver] filas escritas en {config.SILVER_TABLE}: {row_count}")


if __name__ == "__main__":
    main()
