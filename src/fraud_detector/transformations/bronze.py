"""Capa Bronze: ingesta cruda de PaySim con metadata de trazabilidad.

Transformacion pura (DataFrame -> DataFrame). La lectura del CSV y la escritura Delta
viven en `jobs/bronze_job.py`.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

# Esquema explicito del CSV crudo de PaySim (nombres originales del archivo).
# Se declara a mano para no depender de la inferencia de tipos de Spark.
RAW_SCHEMA = StructType(
    [
        StructField("step", IntegerType(), nullable=True),
        StructField("type", StringType(), nullable=True),
        StructField("amount", DoubleType(), nullable=True),
        StructField("nameOrig", StringType(), nullable=True),
        StructField("oldbalanceOrg", DoubleType(), nullable=True),
        StructField("newbalanceOrig", DoubleType(), nullable=True),
        StructField("nameDest", StringType(), nullable=True),
        StructField("oldbalanceDest", DoubleType(), nullable=True),
        StructField("newbalanceDest", DoubleType(), nullable=True),
        StructField("isFraud", IntegerType(), nullable=True),
        StructField("isFlaggedFraud", IntegerType(), nullable=True),
    ]
)


def add_ingestion_metadata(df: DataFrame, source_file: str) -> DataFrame:
    """Agrega columnas de trazabilidad sin alterar los datos crudos."""
    return df.withColumn("_ingestion_timestamp", F.current_timestamp()).withColumn(
        "_source_file", F.lit(source_file)
    )
