"""Job Gold: features + entrenamiento/scoring del modelo de anomalias.

1) Construye las features desde Silver y las escribe en `gold.features`.
2) Entrena un Isolation Forest (sin la etiqueta), puntua todas las transacciones
   y escribe `gold.scored` con `anomaly_score`, `is_anomaly` e `is_fraud` (referencia).
3) Registra el modelo en el Model Registry de Unity Catalog (MLflow).
"""

import sys

# El bundle pasa la raiz `src/` como primer parametro (en serverless no existe __file__).
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])

from pyspark.sql import SparkSession

from fraud_detector import config
from fraud_detector.ml import model as ml_model
from fraud_detector.transformations.gold import FEATURE_COLUMNS, build_features

# Columnas de identificacion que conservamos para la visualizacion (sin duplicar features).
ID_COLUMNS = ["step", "type", "name_orig", "name_dest"]
REGISTERED_MODEL = f"{config.CATALOG}.{config.GOLD_SCHEMA}.fraud_isolation_forest"
CONTAMINATION = 0.01


def main() -> None:
    spark = SparkSession.builder.getOrCreate()

    # --- 1) Features ---
    silver = spark.table(config.SILVER_TABLE)
    features = build_features(silver)
    features.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
        config.GOLD_FEATURES_TABLE
    )
    feature_count = spark.table(config.GOLD_FEATURES_TABLE).count()
    assert feature_count > 0, "Gold features quedo vacio"
    print(f"[gold] features escritas en {config.GOLD_FEATURES_TABLE}: {feature_count}")

    # --- 2) Modelo + scoring (en pandas) ---
    pdf = features.select(*ID_COLUMNS, *FEATURE_COLUMNS, "is_fraud").toPandas()
    model = ml_model.train_isolation_forest(
        pdf, FEATURE_COLUMNS, contamination=CONTAMINATION
    )
    scored_pdf = ml_model.score(model, pdf, FEATURE_COLUMNS)
    metrics = ml_model.evaluate(scored_pdf)
    print(f"[gold] metricas vs is_fraud real: {metrics}")

    scored_sdf = spark.createDataFrame(scored_pdf)
    scored_sdf.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
        config.GOLD_SCORED_TABLE
    )
    scored_count = spark.table(config.GOLD_SCORED_TABLE).count()
    assert scored_count == feature_count, "Scoring perdio filas"
    assert "anomaly_score" in spark.table(config.GOLD_SCORED_TABLE).columns
    print(f"[gold] scored escrito en {config.GOLD_SCORED_TABLE}: {scored_count}")

    # --- 3) Registro en MLflow (Unity Catalog) ---
    import mlflow
    from mlflow.models import infer_signature

    # En un job serverless no hay experimento activo por defecto: lo fijamos bajo el home del usuario.
    current_user = spark.sql("SELECT current_user()").collect()[0][0]
    mlflow.set_experiment(f"/Users/{current_user}/fraud_detector")
    mlflow.set_registry_uri("databricks-uc")

    # Unity Catalog exige firma del modelo (tipos de entrada/salida).
    example = scored_pdf[FEATURE_COLUMNS].head(5)
    signature = infer_signature(scored_pdf[FEATURE_COLUMNS], scored_pdf["is_anomaly"])
    try:
        with mlflow.start_run(run_name="isolation_forest"):
            mlflow.log_param("contamination", CONTAMINATION)
            mlflow.log_param("feature_columns", ",".join(FEATURE_COLUMNS))
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                registered_model_name=REGISTERED_MODEL,
                signature=signature,
                input_example=example,
            )
        print(f"[gold] modelo registrado en {REGISTERED_MODEL}")
    except Exception as exc:  # el registro es best-effort; el entregable es gold.scored
        print(f"[gold] AVISO: no se pudo registrar el modelo en MLflow: {exc}")


if __name__ == "__main__":
    main()
