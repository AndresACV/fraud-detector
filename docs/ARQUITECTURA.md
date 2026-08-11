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
| **Streamlit ↔ Gold** | **Export a Parquet** (app ligera y portable) |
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

**Archivo:** `src/pipeline/bronze.py`

**Responsabilidad:** ingerir el CSV tal cual, con mínimas transformaciones, priorizando **trazabilidad**.

- Lee el CSV desde el Volume con **esquema explícito** (no inferido, para evitar sorpresas de tipos).
- No filtra ni corrige datos; conserva el crudo.
- Agrega columnas de metadata: `_ingestion_timestamp`, `_source_file`.
- Escribe como Delta: `fraud_detector.bronze.transactions`.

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
- Escribe Delta: `fraud_detector.silver.transactions`.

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
- **Alcance confirmado:** el entrenamiento se hace **solo sobre `TRANSFER` + `CASH_OUT`**
  (los únicos tipos donde existe fraude en PaySim). Simplifica el problema y reduce el volumen.

### Salidas
- `fraud_detector.gold.features` — tabla de features (sin etiqueta) para entrenar.
- `fraud_detector.gold.scored` — cada transacción con su `anomaly_score` y `is_anomaly` (según umbral), **junto** con `is_fraud` real para evaluación en la app.

> **Nota de diseño:** para respetar la restricción de "3 archivos (bronze/silver/gold)",
> el **entrenamiento + scoring del modelo vive dentro de `gold.py`**, apoyándose en un módulo
> separado (`src/ml/model.py`). Alternativa futura: extraerlo a un 4º paso del Job.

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

## 11. Estructura del repositorio (propuesta)

```
fraud-detector/
├── README.md
├── LICENSE
├── .env                      # KAGGLE_USERNAME + KAGGLE_API_TOKEN (NO se versiona)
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
5. **Ubicación del modelo:** dentro de `gold.py`, apoyado en `src/ml/model.py`.
6. **Persistencia:** Databricks Model Registry (MLflow / Unity Catalog).
7. **Streamlit:** lee export Parquet de Gold.
8. **Almacenamiento:** catálogo nuevo `fraud_detector` con schemas `raw/bronze/silver/gold`.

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
