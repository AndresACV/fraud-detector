"""Crea catalogo, schemas y volume del pipeline (idempotente).

En Databricks Free Edition el catalogo se crea via SQL para que use Default Storage.
Se ejecuta como un job serverless: `databricks bundle run fraud_setup`.
"""

from pyspark.sql import SparkSession


def main() -> None:
    spark = SparkSession.builder.getOrCreate()

    spark.sql("CREATE CATALOG IF NOT EXISTS fraud_detector")
    for schema in ("raw", "bronze", "silver", "gold"):
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS fraud_detector.{schema}")
    spark.sql("CREATE VOLUME IF NOT EXISTS fraud_detector.raw.landing")

    print("[setup] catalogo, schemas y volume listos")


if __name__ == "__main__":
    main()
