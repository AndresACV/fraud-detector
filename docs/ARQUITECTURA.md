# Arquitectura — Fraud Detector (Pipeline Medallion + Detección de Anomalías)

> Documento de diseño. **Aún no hay código.** Su objetivo es alinear el alcance,
> las decisiones técnicas y el flujo de trabajo antes de implementar.

---

## 0. Decisiones confirmadas

| Tema | Decisión |
|---|---|
| **Kaggle** | `KAGGLE_USERNAME = andrscalvovargas`, `KAGGLE_API_TOKEN` = key, en `.env` local |
| **Ingesta** | **Opción A**: bootstrap local descarga y sube el CSV al Volume |
| **Alcance ML** | Entrenar **solo sobre `TRANSFER` + `CASH_OUT`** (donde vive el fraude; más simple) |
| **Algoritmo** | **Isolation Forest** (scikit-learn) con muestreo — el más convencional y directo |
| **Persistencia modelo** | **Databricks Model Registry (MLflow en Unity Catalog)** |
| **Visualización** | **Databricks App (Streamlit)** que lee un **Parquet** exportado de `gold.scored` |
| **Almacenamiento** | **Nuevo catálogo** `fraud_detector` con schemas `raw`, `bronze`, `silver`, `gold` |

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
- **Arquitectura limpia**: transformaciones puras (DataFrame → DataFrame) separadas de la E/S.
- **Unit testing por tiers**: lógica Python pura en local (sin Java) y transformaciones Spark en Databricks vía CLI.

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
    K["Kaggle PaySim1<br/>CSV ~470MB"] -->|Kaggle API| V["UC Volume<br/>fraud_detector.raw.landing"]
    V --> B["Bronze<br/>fraud_detector.bronze.transactions"]
    B --> S["Silver<br/>fraud_detector.silver.transactions"]
    S --> G["Gold<br/>fraud_detector.gold.features + scored"]
    G --> ML["Isolation Forest<br/>+ Model Registry"]
    ML --> G
    G --> P["Export Parquet"]
    P --> ST["App Streamlit<br/>exploracion interactiva"]

    subgraph JOB["Databricks Job (orquestacion)"]
        B
        S
        G
    end
```

**Flujo resumido:** Kaggle → Volume → Bronze → Silver → Gold (features + scoring) → Streamlit.

---

## 5. Ingesta de datos (Kaggle → Volume)

- Credenciales (en `.env` local, fuera de git):
  - `KAGGLE_USERNAME = andrscalvovargas`
  - `KAGGLE_API_TOKEN` = el `key` de la API de Kaggle.
- **Opción A (confirmada):** un paso de **bootstrap local** (`scripts/bootstrap_data.py`) descarga el
  dataset desde Kaggle con la CLI/API y lo sube al **Volume de Unity Catalog**
  `/Volumes/fraud_detector/raw/landing/`.
- Es **idempotente**: si el archivo ya está en el Volume, no se vuelve a descargar.

> Nota de implementación: la librería `kaggle` lee `KAGGLE_USERNAME` y `KAGGLE_KEY` del entorno.
> El bootstrap mapeará `KAGGLE_API_TOKEN` → `KAGGLE_KEY` al cargar el `.env`.

---

## 6. Capa Bronze — datos crudos

**Archivo (transformación pura):** `src/fraud_detector/transformations/bronze.py`
**Archivo (job / E-S):** `src/fraud_detector/jobs/bronze_job.py`

**Responsabilidad:** ingerir el CSV tal cual, con mínimas transformaciones, priorizando **trazabilidad**.

- Lee el CSV desde el Volume con **esquema explícito** (no inferido, para evitar sorpresas de tipos).
- No filtra ni corrige datos; conserva el crudo.
- Agrega columnas de metadata: `_ingestion_timestamp`, `_source_file`.
- Escribe como Delta: `fraud_detector.bronze.transactions`.

**Principio:** Bronze es la "fuente de verdad reproducible". Si algo falla aguas abajo, siempre podemos reprocesar desde aquí.

---

## 7. Capa Silver — datos limpios

**Archivo (transformación pura):** `src/fraud_detector/transformations/silver.py`
**Archivo (job / E-S):** `src/fraud_detector/jobs/silver_job.py`

**Responsabilidad:** limpiar, tipar y estandarizar. Datos **confiables y consistentes**.

- Normaliza nombres de columnas (`snake_case`).
- Corrige/valida tipos (montos y saldos como `double`, `step` como `int`).
- Elimina duplicados exactos.
- Estandariza `type` (ej. unificar `CASH-OUT` / `CASH_OUT`).
- Marca cuentas de comercio (`is_merchant_dest` = destino inicia con `M`).
- Validaciones de calidad (montos no negativos, no nulos en campos clave) con conteo de descartes.
- **Importante:** `is_fraud` se **mantiene en una tabla/columna separada de referencia** y NO se propaga como feature hacia Gold para el entrenamiento.
- Escribe Delta: `fraud_detector.silver.transactions`.

---

## 8. Capa Gold — features listos para ML

**Archivo (transformación pura):** `src/fraud_detector/transformations/gold.py`
**Archivo (job / E-S + scoring):** `src/fraud_detector/jobs/gold_job.py`

**Responsabilidad:** construir el **conjunto de features** para el modelo y ejecutar el **scoring**.

### Feature engineering (didáctico y basado en el dominio)
- **Errores de saldo** (señal clásica de fraude en PaySim):
  - `error_balance_orig = new_balance_orig + amount - old_balance_orig`
  - `error_balance_dest = old_balance_dest + amount - new_balance_dest`
- **Flags de saldo cero** en origen/destino.
- **Codificación de `type`** (one-hot o índice).
- **Ratios/transformaciones** de `amount` (ej. log del monto).
- **Alcance confirmado:** el entrenamiento se hace **solo sobre `TRANSFER` + `CASH_OUT`**
  (los únicos tipos donde existe fraude en PaySim). Simplifica el problema y reduce el volumen.

### Salidas
- `fraud_detector.gold.features` — tabla de features (sin etiqueta) para entrenar.
- `fraud_detector.gold.scored` — cada transacción con su `anomaly_score` y `is_anomaly` (según umbral), **junto** con `is_fraud` real para evaluación en la app.

> **Nota de diseño:** para respetar la restricción de "3 pasos (bronze/silver/gold)",
> el **entrenamiento + scoring del modelo vive en `gold_job.py`**, apoyándose en un módulo
> separado y testeable (`src/fraud_detector/ml/model.py`). Alternativa futura: extraerlo a un 4º paso del Job.

---

## 9. Modelo de Machine Learning (no supervisado)

### Enfoque
Detección de **anomalías**: el modelo aprende el patrón de las transacciones "normales" y
asigna un **score de anomalía** alto a las que se desvían. **No ve `isFraud` durante el entrenamiento.**

### Algoritmo (confirmado)
- **Isolation Forest** (scikit-learn) — el más convencional, intuitivo y explicable para principiantes.
  - Escala: como solo usamos `TRANSFER` + `CASH_OUT`, el volumen baja mucho; si sigue siendo
    grande, se entrena sobre una **muestra representativa** y se puntúa el resto.

### Evaluación (aquí SÍ usamos `isFraud`)
- Ordenar por `anomaly_score` y comparar contra `is_fraud` real.
- Métricas: **precisión, recall, F1**, y sobre todo **PR-AUC** (adecuada para clases desbalanceadas).
- **Matriz de confusión** en función del umbral elegido.
- Comparación opcional contra `isFlaggedFraud` (la regla naive del dataset).

### Persistencia del modelo (confirmado)
- Se registra el modelo entrenado en el **Databricks Model Registry (MLflow sobre Unity Catalog)**,
  para versionarlo y reutilizarlo sin reentrenar.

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

## 11. Estructura del repositorio (arquitectura limpia)

**Principio clave:** separar **transformaciones puras** (reciben un DataFrame y devuelven un DataFrame,
sin leer ni escribir nada) de los **jobs** (que hacen E/S: leer del Volume/tablas, invocar la
transformación y escribir el resultado). Así las transformaciones se prueban con DataFrames pequeños
en memoria, sin depender de Databricks ni de Kaggle.

```
fraud-detector/
├── README.md
├── LICENSE
├── .env                       # KAGGLE_USERNAME + KAGGLE_API_TOKEN (NO se versiona)
├── .gitignore
├── pyproject.toml             # config del paquete, pytest y herramientas
├── requirements.txt           # deps de runtime (pyspark, scikit-learn, mlflow, streamlit...)
├── requirements-dev.txt       # deps de desarrollo (pytest, chispa...)
├── databricks.yml             # Databricks Asset Bundle (define el Job)
├── docs/
│   └── ARQUITECTURA.md        # este documento
├── data/                      # (opcional) landing local; ignorado por git
├── scripts/
│   └── bootstrap_data.py      # descarga Kaggle -> sube al UC Volume
├── src/
│   └── fraud_detector/
│       ├── __init__.py
│       ├── config.py          # catalogo, schemas, rutas del Volume
│       ├── ingestion/
│       │   └── kaggle_loader.py   # descarga/subida (frontera de E/S)
│       ├── transformations/   # PURO: DataFrame -> DataFrame (testeable)
│       │   ├── bronze.py
│       │   ├── silver.py
│       │   └── gold.py
│       ├── ml/
│       │   └── model.py           # Isolation Forest: entrenar + puntuar
│       └── jobs/              # entrypoints delgados (E/S + orquestacion)
│           ├── bronze_job.py
│           ├── silver_job.py
│           └── gold_job.py
├── tests/                     # unit tests con pytest + Spark local
│   ├── conftest.py            # fixture de SparkSession compartida
│   ├── test_bronze.py
│   ├── test_silver.py
│   ├── test_gold.py
│   └── test_model.py
└── app/
    └── streamlit_app.py       # visualizacion interactiva
```

> Nombres tentativos; se ajustan al implementar.

---

## 12. Visualización — App Streamlit interactiva

**Archivo:** `app/streamlit_app.py`. Lee un **export Parquet** generado desde Gold (decisión confirmada:
app ligera y portable, sin conexión en vivo al warehouse).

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

- **Catálogo (nuevo):** `fraud_detector`.
- **Volume raw:** `fraud_detector.raw.landing` → `/Volumes/fraud_detector/raw/landing/`.
- **Schemas / tablas:**
  - `fraud_detector.bronze.transactions`
  - `fraud_detector.silver.transactions`
  - `fraud_detector.gold.features`
  - `fraud_detector.gold.scored`

> Si Free Edition restringe la creación de catálogos, se cae de vuelta al catálogo `workspace`
> con schemas `fraud_bronze` / `fraud_silver` / `fraud_gold`.

---

## 14. Autenticación y secretos

- **Databricks:** autenticación por **Databricks CLI** (perfil configurado con `databricks configure` / OAuth).
- **Kaggle:** en `.env` local (fuera de git vía `.gitignore`):
  - `KAGGLE_USERNAME = andrscalvovargas`
  - `KAGGLE_API_TOKEN` = el `key` de la API.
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

## 16. Decisiones cerradas

Todos los puntos previamente abiertos quedaron resueltos (ver §0):

1. **Kaggle:** `KAGGLE_USERNAME = andrscalvovargas` + `KAGGLE_API_TOKEN` (key) en `.env`.
2. **Descarga:** Opción A — bootstrap local sube el CSV al Volume.
3. **Alcance ML:** solo `TRANSFER` + `CASH_OUT`.
4. **Algoritmo:** Isolation Forest (scikit-learn) con muestreo si hace falta.
5. **Ubicación del modelo:** dentro de `gold_job.py`, apoyado en `src/fraud_detector/ml/model.py`.
6. **Persistencia:** Databricks Model Registry (MLflow / Unity Catalog).
7. **Streamlit:** lee export Parquet de Gold.
8. **Almacenamiento:** catálogo nuevo `fraud_detector` con schemas `raw/bronze/silver/gold`.

---

## 17. Estrategia de pruebas (Unit Testing)

**Filosofía:** construir por partes y **probar cada pieza antes de asumir que funciona**. Nada se
integra al pipeline sin validación.

**Decisión clave:** **NO corremos PySpark en local** (sin Java). Por eso las pruebas se dividen en tiers
según dónde corren.

### Tier 1 — Unit tests locales (pytest, Python puro, sin Java)
Rápidos, corren en segundos con `pytest`. Cubren la lógica que **no depende de Spark**:
- **Modelo ML (`ml/model.py`):** trabaja sobre `pandas`/`scikit-learn`. Se prueba su contrato:
  la salida tiene `anomaly_score` e `is_anomaly`, el score es determinista con `random_state`,
  e `is_anomaly` respeta el umbral.
- **Ingesta (`ingestion/kaggle_loader.py`):** con **mocks** (sin descargar de verdad): idempotencia
  (no re-descargar si el archivo existe) y manejo de credenciales desde `.env`.
- **Config / helpers puros:** nombres de tablas y rutas construidos correctamente.

```
pip install -r requirements-dev.txt
pytest                # corre solo Tier 1 (marca 'spark' excluida por defecto)
```

### Tier 2 — Pruebas de transformaciones Spark (se ejecutan en Databricks)
Las transformaciones `bronze/silver/gold` necesitan un `SparkSession`, que **solo existe en el cluster**.
- Se escriben como `pytest` con la marca `@pytest.mark.spark` y un fixture `spark` que toma la sesión
  activa del cluster (`SparkSession.builder.getOrCreate()`).
- Se ejecutan **en Databricks vía CLI**, no en local:
  ```
  databricks bundle run run_tests    # job que corre: pytest -m spark
  ```
- Prueban la lógica con **DataFrames diminutos en memoria** (no el dataset completo): esquema aplicado,
  columnas renombradas, duplicados eliminados, `error_balance_*` calculadas bien (incluye casos borde),
  filtro a `TRANSFER`/`CASH_OUT`, y que la etiqueta no se filtre como feature.

### Tier 3 — Validaciones de datos dentro de los jobs
Cada job (`*_job.py`) incluye **asserts de calidad** que **fallan el run** si algo está mal:
conteos de filas > 0, ausencia de nulos en campos clave, y verificación de esquema esperado.
Así, al correr el pipeline real con `databricks bundle run`, obtenemos validación de extremo a extremo.

### Flujo de validación completo (vía Databricks CLI)
1. `pytest` local → Tier 1 verde.
2. `databricks bundle deploy` → sube código + tests al workspace.
3. `databricks bundle run run_tests` → Tier 2 verde en el cluster.
4. `databricks bundle run fraud_pipeline` → corre bronze→silver→gold con las validaciones Tier 3.

### Herramientas
- **`pytest`** como runner (local y en Databricks).
- **`unittest.mock`** para las fronteras de E/S en Tier 1.
- Comparación de DataFrames en Tier 2 con `collect()` + aserciones (sin dependencias extra en el cluster).

---

## 18. Próximos pasos

1. Scaffolding del repo (§11): `.gitignore`, `pyproject.toml`, `requirements*.txt`, paquete `fraud_detector`.
2. Configurar entorno de pruebas (venv + PySpark + pytest) y validar con un test trivial.
3. Implementar cada capa **con su test**: Bronze → Silver → Gold → Model (rojo → verde por partes).
4. Implementar `bootstrap_data.py` (ingesta Kaggle → Volume) con mocks en las pruebas.
5. Definir y desplegar el Job (`databricks bundle deploy` / `run`).
6. Export Parquet + app Streamlit.
7. Documentar en el README cómo replicarlo (para los estudiantes).
```
