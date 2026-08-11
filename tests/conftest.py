"""Fixtures compartidas para pytest.

En local solo corren las pruebas de "Tier 1" (Python puro). Las pruebas marcadas
`@pytest.mark.spark` usan el fixture `spark` y se ejecutan en Databricks, donde ya
existe un cluster con Spark.
"""

import pytest


@pytest.fixture(scope="session")
def spark():
    """Devuelve la SparkSession activa (la del cluster de Databricks).

    Importa pyspark de forma perezosa para que el entorno local (sin Java/Spark)
    pueda recolectar los tests sin fallar; el fixture solo se materializa cuando se
    ejecuta una prueba marcada `spark`.
    """
    from pyspark.sql import SparkSession

    return SparkSession.builder.appName("fraud-detector-tests").getOrCreate()
