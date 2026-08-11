# Arquitectura — Fraud Detector (Pipeline Medallion + Detección de Anomalías)

> Documento de diseño. **Aún no hay código.** Su objetivo es alinear el alcance,
> las decisiones técnicas y el flujo de trabajo antes de implementar.

---

## 1. Objetivo

Construir un pipeline de datos **Bronze → Silver → Gold** en **Databricks Free Edition**
usando el dataset **PaySim1** (transacciones financieras simuladas), dejando una **capa Gold
lista para Machine Learning**. Sobre esa capa se entrena un **modelo NO supervisado de detección
de anomalías** que marca transacciones "sospechosas de fraude" **sin usar la etiqueta real durante
el entrenamiento**. Finalmente, una **app Streamlit interactiva** permite a los estudiantes explorar
resultados y entender el compromiso entre detectar fraude y generar falsas alarmas.

### Público objetivo
- **Principiantes en ML**: el código y la doc explican los conceptos clave (anomalía, umbral, precisión/recall).
- **Intermedios en Data Engineering**: se aplican buenas prácticas de arquitectura medallion, Delta Lake, orquestación con Jobs y despliegue por CLI.

---

## 2. Alcance

### Dentro del alcance
- Ingesta automatizada del dataset desde Kaggle hacia un **Volume de Unity Catalog**.
- 3 capas medallion en **Delta Lake**: bronze (crudo), silver (limpio), gold (features para ML).
- Modelo no supervisado de anomalías entrenado sobre Gold; genera un **score de anomalía** por transacción.
- Evaluación del modelo **usando `isFraud` solo como verdad de referencia** (nunca como input de entrenamiento).
- Orquestación como un **Databricks Job** con 3 tareas encadenadas.
- Despliegue reproducible con **Databricks Asset Bundles** vía CLI.
- App **Streamlit** interactiva conectada a la capa Gold.

### Fuera del alcance (por ahora)
- Streaming / ingesta en tiempo real (el dataset es un archivo estático).
- Reentrenamiento automático / MLOps avanzado (MLflow model registry, CI/CD completo).
- Múltiples modelos en producción o A/B testing.
- Autenticación de usuarios en la app Streamlit.

---

## 3. Dataset PaySim1

Datos **simulados** de transacciones de dinero móvil, diseñados para investigación de fraude.

- **Volumen:** ~6.36 millones de filas, ~470 MB en CSV.
- **Fuente:** Kaggle — `ealaxi/paysim1`.

### Columnas

| Columna | Descripción | Uso en el proyecto |
|---|---|---|
| `step` | Unidad de tiempo (1 step = 1 hora; hasta 744 = 30 días) | Feature temporal |
| `type` | Tipo: `CASH-IN`, `CASH-OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` | Feature categórico |
| `amount` | Monto de la transacción | Feature numérico |
| `nameOrig` | Cuenta origen | Identificador (no feature directo) |
| `oldbalanceOrg` | Saldo origen antes | Feature / base de features derivadas |
| `newbalanceOrig` | Saldo origen después | Feature / base de features derivadas |
| `nameDest` | Cuenta destino | Identificador (los que inician con `M` son comercios) |
| `oldbalanceDest` | Saldo destino antes | Feature / base de features derivadas |
| `newbalanceDest` | Saldo destino después | Feature / base de features derivadas |
| `isFraud` | **1 si es fraude real** | ⚠️ **Solo para evaluación**, nunca para entrenar |
| `isFlaggedFraud` | Marca del sistema simulado (regla naive) | Referencia comparativa opcional |

### Hechos importantes (didácticos)
- El fraude **solo ocurre en transacciones `TRANSFER` y `CASH_OUT`** en este dataset.
- Fuerte **desbalance de clases**: el fraude es ~0.13% de las transacciones.
- Existen **inconsistencias de saldo** aprovechables como señal (ver features en Gold).

> **La "trampa" pedagógica:** aunque tenemos la etiqueta `isFraud`, la escondemos.
> Simulamos el escenario real donde **no sabemos qué transacción es fraude** y debemos
> descubrir anomalías. La etiqueta solo se usa al final para medir qué tan bien lo hicimos.

---

## 4. Arquitectura general

```mermaid
flowchart LR
    K["Kaggle PaySim1<br/>CSV ~470MB"] -->|Kaggle API| V["UC Volume<br/>landing/raw"]
    V --> B["Bronze<br/>bronze.transactions<br/>Delta"]
    B --> S["Silver<br/>silver.transactions<br/>Delta limpio"]
    S --> G["Gold<br/>gold.features + gold.scored<br/>Delta listo para ML"]
    G --> ML["Modelo no supervisado<br/>Isolation Forest"]
    ML --> G
    G --> ST["App Streamlit<br/>exploracion interactiva"]

    subgraph JOB["Databricks Job (orquestacion)"]
        B
        S
        G
    end
```

**Flujo resumido:** Kaggle → Volume → Bronze → Silver → Gold (features + scoring) → Streamlit.

---

## 5. Ingesta de datos (Kaggle → Volume)

- Credencial: `KAGGLE_API_TOKEN` en `.env` local.
- Estrategia: un paso de **bootstrap** descarga el dataset desde Kaggle y lo sube a un
  **Volume de Unity Catalog** (`/Volumes/workspace/fraud_raw/landing/`).
- Es **idempotente**: si el archivo ya está en el Volume, no se vuelve a descargar.

> ⚠️ **Punto abierto:** la API oficial de Kaggle normalmente requiere **usuario + key**
> (`KAGGLE_USERNAME` + `KAGGLE_KEY`) o el archivo `kaggle.json`. Necesitamos confirmar si
> `KAGGLE_API_TOKEN` contiene el `key` y de dónde sale el `username`. Ver §14 y §16.

**Decisión de dónde corre la descarga:**
- **Opción A (recomendada para simplicidad):** bootstrap local con CLI que sube el CSV al Volume una sola vez.
- **Opción B (más cloud-native):** el propio Job descarga desde Kaggle usando **Databricks Secrets**.

Recomendación inicial: **Opción A** por ser más simple y didáctica para principiantes; migrable a B después.

---

## 6. Capa Bronze — datos crudos

**Archivo:** `src/pipeline/bronze.py`

**Responsabilidad:** ingerir el CSV tal cual, con mínimas transformaciones, priorizando **trazabilidad**.

- Lee el CSV desde el Volume con **esquema explícito** (no inferido, para evitar sorpresas de tipos).
- No filtra ni corrige datos; conserva el crudo.
- Agrega columnas de metadata: `_ingestion_timestamp`, `_source_file`.
- Escribe como Delta: `workspace.fraud_bronze.transactions`.

**Principio:** Bronze es la "fuente de verdad reproducible". Si algo falla aguas abajo, siempre podemos reprocesar desde aquí.

---

## 7. Capa Silver — datos limpios

**Archivo:** `src/pipeline/silver.py`

**Responsabilidad:** limpiar, tipar y estandarizar. Datos **confiables y consistentes**.

- Normaliza nombres de columnas (`snake_case`).
- Corrige/valida tipos (montos y saldos como `double`, `step` como `int`).
- Elimina duplicados exactos.
- Estandariza `type` (ej. unificar `CASH-OUT` / `CASH_OUT`).
- Marca cuentas de comercio (`is_merchant_dest` = destino inicia con `M`).
- Validaciones de calidad (montos no negativos, no nulos en campos clave) con conteo de descartes.
- **Importante:** `is_fraud` se **mantiene en una tabla/columna separada de referencia** y NO se propaga como feature hacia Gold para el entrenamiento.
- Escribe Delta: `workspace.fraud_silver.transactions`.

---

## 8. Capa Gold — features listos para ML

**Archivo:** `src/pipeline/gold.py`

**Responsabilidad:** construir el **conjunto de features** para el modelo y ejecutar el **scoring**.

### Feature engineering (didáctico y basado en el dominio)
- **Errores de saldo** (señal clásica de fraude en PaySim):
  - `error_balance_orig = new_balance_orig + amount - old_balance_orig`
  - `error_balance_dest = old_balance_dest + amount - new_balance_dest`
- **Flags de saldo cero** en origen/destino.
- **Codificación de `type`** (one-hot o índice).
- **Ratios/transformaciones** de `amount` (ej. log del monto).
- Foco en `TRANSFER` y `CASH_OUT` (donde vive el fraude) — decisión a validar (ver §16).

### Salidas
- `workspace.fraud_gold.features` — tabla de features (sin etiqueta) para entrenar.
- `workspace.fraud_gold.scored` — cada transacción con su `anomaly_score` y `is_anomaly` (según umbral), **junto** con `is_fraud` real para evaluación en la app.

> **Nota de diseño:** para respetar la restricción de "3 archivos (bronze/silver/gold)",
> el **entrenamiento + scoring del modelo vive dentro de `gold.py`**, en un módulo/función
> claramente separado (`model.py` importado por gold). Alternativa futura: extraerlo a un 4º
> paso del Job. Decisión abierta en §16.

---

## 9. Modelo de Machine Learning (no supervisado)

### Enfoque
Detección de **anomalías**: el modelo aprende el patrón de las transacciones "normales" y
asigna un **score de anomalía** alto a las que se desvían. **No ve `isFraud` durante el entrenamiento.**

### Algoritmo propuesto
- **Principal: Isolation Forest** (scikit-learn) — estándar, intuitivo y explicable para principiantes.
  - Consideración de escala: PaySim tiene ~6.3M filas. Se entrena sobre una **muestra representativa**
    (o el subconjunto `TRANSFER`/`CASH_OUT`) y se puntúa el resto. A validar.
- **Alternativa Spark-native (escalable):** anomalía por **distancia a centroides de KMeans** (Spark MLlib),
  totalmente distribuido. Útil si queremos evitar muestreo.

### Evaluación (aquí SÍ usamos `isFraud`)
- Ordenar por `anomaly_score` y comparar contra `is_fraud` real.
- Métricas: **precisión, recall, F1**, y sobre todo **PR-AUC** (adecuada para clases desbalanceadas).
- **Matriz de confusión** en función del umbral elegido.
- Comparación opcional contra `isFlaggedFraud` (la regla naive del dataset).

### Persistencia del modelo
- Guardar el modelo entrenado (ej. con MLflow o como artefacto en un Volume) para que Streamlit
  no tenga que reentrenar. Decisión de implementación en §16.

---

## 10. Orquestación

- **Un Databricks Job** llamado `fraud_pipeline` con **3 tareas encadenadas**:
  1. `bronze` → 2. `silver` → 3. `gold` (dependencias lineales).
- Compute: **serverless** (Free Edition).
- Definición y despliegue con **Databricks Asset Bundles** (`databricks.yml`), versionado en git.

```mermaid
flowchart LR
    T1["Tarea: bronze"] --> T2["Tarea: silver"] --> T3["Tarea: gold + scoring"]
```

---

## 11. Estructura del repositorio (propuesta)

```
fraud-detector/
├── README.md
├── LICENSE
├── .env                      # KAGGLE_API_TOKEN (NO se versiona)
├── .gitignore
├── databricks.yml            # Databricks Asset Bundle (define el Job)
├── requirements.txt          # deps locales (streamlit, kaggle, etc.)
├── docs/
│   └── ARQUITECTURA.md       # este documento
├── data/                     # (opcional) landing local antes de subir al Volume
├── scripts/
│   └── bootstrap_data.py     # descarga Kaggle -> sube al UC Volume
├── src/
│   ├── pipeline/
│   │   ├── bronze.py
│   │   ├── silver.py
│   │   └── gold.py
│   └── ml/
│       └── model.py          # Isolation Forest: entrenar + puntuar (usado por gold.py)
└── app/
    └── streamlit_app.py      # visualización interactiva
```

> Nombres tentativos; se ajustan al implementar.

---

## 12. Visualización — App Streamlit interactiva

**Archivo:** `app/streamlit_app.py`. Se conecta a Gold (vía `databricks-sql-connector` o un export Parquet/muestra).

### Experiencia central (lo más importante e interactivo)
1. **Slider de umbral de anomalía**: al moverlo, en vivo:
   - cambia cuántas transacciones se marcan como sospechosas,
   - se recalculan **precisión / recall / F1** contra `isFraud` real,
   - se actualiza la **matriz de confusión**.
   > Enseña el compromiso: bajar el umbral atrapa más fraude pero genera más falsas alarmas.
2. **Distribución del `anomaly_score`** con las transacciones de fraude real resaltadas encima,
   para ver visualmente qué tan separables son.
3. **Filtros interactivos**: por `type` de transacción y rango de `amount`.
4. **Tabla de "Top anomalías"**: las transacciones con mayor score, con su detalle.
5. **KPIs del pipeline** (opcional): conteos Bronze → Silver → Gold para mostrar el flujo de datos.

### Principio de diseño
La app debe hacer que un principiante **entienda el problema del fraude y del umbral en 2 minutos**,
sin leer código.

---

## 13. Almacenamiento y nomenclatura (Unity Catalog)

- **Catálogo:** `workspace` (default de Free Edition).
- **Volume raw:** `workspace.fraud_raw.landing` → `/Volumes/workspace/fraud_raw/landing/`.
- **Schemas / tablas:**
  - `workspace.fraud_bronze.transactions`
  - `workspace.fraud_silver.transactions`
  - `workspace.fraud_gold.features`
  - `workspace.fraud_gold.scored`

> Ajustable si Free Edition impone restricciones de creación de catálogos/schemas.

---

## 14. Autenticación y secretos

- **Databricks:** autenticación por **Databricks CLI** (perfil configurado con `databricks configure` / OAuth).
- **Kaggle:** `KAGGLE_API_TOKEN` en `.env` local (fuera de git vía `.gitignore`).
- Si se elige la Opción B (§5), las credenciales de Kaggle se guardan como **Databricks Secrets**
  y el Job las lee en tiempo de ejecución.
- **Nunca** se versionan credenciales ni el CSV crudo.

---

## 15. Flujo de trabajo (CLI) — visión de alto nivel

1. Configurar CLI y perfil de Databricks (una vez).
2. `python scripts/bootstrap_data.py` → descarga PaySim y lo sube al Volume.
3. `databricks bundle deploy` → crea/actualiza el Job en el workspace.
4. `databricks bundle run fraud_pipeline` → ejecuta Bronze → Silver → Gold.
5. `streamlit run app/streamlit_app.py` → explora los resultados.

> Los comandos exactos se detallarán al implementar; aquí solo se fija la secuencia.

---

## 16. Puntos abiertos / decisiones a confirmar

1. **Token de Kaggle:** ¿`KAGGLE_API_TOKEN` es el `key`? ¿Cómo obtenemos el `KAGGLE_USERNAME`?
   ¿Prefieres usar `kaggle.json` en su lugar?
2. **Descarga:** ¿Opción A (bootstrap local, recomendada) u Opción B (Job descarga con Secrets)?
3. **Alcance de datos para ML:** ¿Entrenamos sobre **todas** las transacciones o solo `TRANSFER` + `CASH_OUT`
   (donde ocurre el fraude)? Afecta realismo vs. rendimiento.
4. **Escala del modelo:** Isolation Forest con **muestreo** (más simple) vs. KMeans **Spark-native**
   (sin muestreo, más escalable). ¿Preferencia?
5. **Ubicación del modelo:** ¿dentro de `gold.py` (mantiene 3 archivos) o como **4ª tarea** del Job (más limpio)?
6. **Persistencia del modelo:** ¿MLflow o artefacto en Volume?
7. **Conexión de Streamlit a Gold:** ¿`databricks-sql-connector` en vivo o **export a Parquet/muestra**
   para que la app sea ligera y portable?
8. **Nombres de catálogo/schema:** ¿te sirve el esquema propuesto en §13?

---

## 17. Próximos pasos

1. Cerrar los **puntos abiertos** de §16.
2. Crear el scaffolding del repositorio (§11) con `.gitignore`, `requirements.txt`, `databricks.yml`.
3. Implementar `bootstrap_data.py` (ingesta Kaggle → Volume).
4. Implementar `bronze.py`, `silver.py`, `gold.py` + `model.py`.
5. Definir y desplegar el Job (`databricks bundle deploy` / `run`).
6. Construir la app Streamlit.
7. Documentar en el README cómo replicarlo (para los estudiantes).
```
