"""Radar de Fraude — explorador visual, interactivo y didactico de PaySim.

No es un tablero de metricas de ML: es una forma visual de *entender y ver* el fraude,
con todo el contexto (origen de los datos, esquema, glosario y como funciona por detras)
incrustado en la propia app. Lee la muestra `data/scored_sample.parquet` (exportada de
gold.scored), asi que funciona igual en local y como Databricks App.
"""

from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_PATH = Path(__file__).resolve().parent / "data" / "scored_sample.parquet"

FRAUD_COLOR = "#FF3B6B"
LEGIT_COLOR = "#3AA0FF"

# --- Hechos del dataset completo (no de la muestra) ---
FULL_ROWS = 6_362_620
FRAUD_PRONE_ROWS = 2_770_409
TOTAL_FRAUD = 8_213

# Esquema original de PaySim (nombre en el CSV -> significado).
SCHEMA = [
    ("step", "int", "Unidad de tiempo: 1 step = 1 hora. Va de 1 a 744 (30 dias)."),
    ("type", "texto", "Tipo de transaccion: CASH_IN, CASH_OUT, TRANSFER, PAYMENT, DEBIT."),
    ("amount", "decimal", "Monto de la transaccion."),
    ("nameOrig", "texto", "Cuenta de origen (quien envia el dinero)."),
    ("oldbalanceOrg", "decimal", "Saldo del origen ANTES de la transaccion."),
    ("newbalanceOrig", "decimal", "Saldo del origen DESPUES de la transaccion."),
    ("nameDest", "texto", "Cuenta destino. Si empieza con 'M' es un comercio."),
    ("oldbalanceDest", "decimal", "Saldo del destino ANTES."),
    ("newbalanceDest", "decimal", "Saldo del destino DESPUES."),
    ("isFraud", "0/1", "Etiqueta REAL de fraude. Solo se usa para evaluar, no para entrenar."),
    ("isFlaggedFraud", "0/1", "Marca de una regla simple del simulador (transferencias enormes)."),
]

# Glosario de tipos de transaccion.
TYPES = [
    ("CASH_IN", "Depositar efectivo en la cuenta (sube el saldo).", False),
    ("CASH_OUT", "Retirar efectivo del sistema. Aqui el fraude 'materializa' el robo.", True),
    ("TRANSFER", "Enviar dinero a otra cuenta. Primer paso del fraude tipico.", True),
    ("PAYMENT", "Pagar a un comercio.", False),
    ("DEBIT", "Enviar dinero a una tarjeta/banco.", False),
]

# Features que construimos en la capa Gold para el modelo.
FEATURES_DOC = [
    ("error_balance_orig", "new_balance_orig + amount - old_balance_orig. Si no da 0, el saldo no cuadra: senal de fraude."),
    ("error_balance_dest", "old_balance_dest + amount - new_balance_dest. Misma idea en la cuenta destino."),
    ("amount_log", "log(1 + monto). Suaviza montos muy grandes para el modelo."),
    ("is_transfer", "1 si es TRANSFER, 0 si es CASH_OUT."),
    ("anomaly_score", "Que tan 'raro' es respecto al patron normal. Mayor = mas anomalo."),
    ("is_anomaly", "1 si el modelo lo marca como sospechoso segun su umbral."),
]

st.set_page_config(page_title="Radar de Fraude", page_icon="🕵️", layout="wide")

st.markdown(
    """
    <style>
      .stApp { background: radial-gradient(1200px 600px at 20% -10%, #17203a 0%, #0b1020 55%); }
      h1, h2, h3 { color: #eaf0ff; }
      .hero { font-size: 2.3rem; font-weight: 800; letter-spacing: .5px;
              background: linear-gradient(90deg,#FF3B6B,#FFB443);
              -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
      .sub { color:#9fb0d0; margin-top:-8px; }
      [data-testid="stMetricValue"] { color:#eaf0ff; }
      .card { background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08);
              border-radius:12px; padding:14px 16px; margin-bottom:10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["day"] = (df["step"] // 24).astype(int)
    df["hour"] = (df["step"] % 24).astype(int)
    df["clase"] = df["is_fraud"].map({0: "Legitima", 1: "Fraude"})
    return df


def pipeline_graph() -> str:
    """Diagrama Graphviz del pipeline medallion + modelo."""
    return """
    digraph {
      rankdir=LR; bgcolor="transparent";
      node [style="filled,rounded", shape=box, fontname="Arial", fontcolor="#0b1020"];
      edge [color="#9fb0d0"];
      kaggle [label="Kaggle PaySim\\nCSV 493 MB", fillcolor="#FFD166"];
      bronze [label="Bronze\\ncrudo + metadata", fillcolor="#CD7F32"];
      silver [label="Silver\\nlimpio, snake_case", fillcolor="#C0C0C0"];
      gold   [label="Gold\\nfeatures ML", fillcolor="#FFB443"];
      model  [label="Isolation Forest\\n(sin ver la etiqueta)", fillcolor="#FF3B6B", fontcolor="#ffffff"];
      scored [label="gold.scored\\nanomaly_score", fillcolor="#3AA0FF", fontcolor="#ffffff"];
      app    [label="Esta app", fillcolor="#8AE234"];
      kaggle -> bronze -> silver -> gold -> model -> scored -> app;
    }
    """


def network_figure(fraud_df: pd.DataFrame, max_edges: int) -> go.Figure:
    """Grafo de flujo de dinero: cuentas conectadas por transacciones fraudulentas."""
    top = fraud_df.nlargest(max_edges, "amount")
    graph = nx.from_pandas_edgelist(top, "name_orig", "name_dest", ["amount"])
    pos = nx.spring_layout(graph, seed=42, k=0.6)

    edge_x, edge_y = [], []
    for a, b in graph.edges():
        edge_x += [pos[a][0], pos[b][0], None]
        edge_y += [pos[a][1], pos[b][1], None]

    node_x = [pos[n][0] for n in graph.nodes()]
    node_y = [pos[n][1] for n in graph.nodes()]
    degrees = [graph.degree(n) for n in graph.nodes()]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=1, color="rgba(255,59,107,0.45)"), hoverinfo="none",
    )
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers",
        marker=dict(
            size=[8 + 4 * d for d in degrees], color=degrees, colorscale="Sunsetdark",
            line=dict(width=1, color="#0b1020"), showscale=False,
        ),
        text=[f"{n}<br>conexiones: {d}" for n, d in zip(graph.nodes(), degrees)],
        hoverinfo="text",
    )
    fig = go.Figure([edge_trace, node_trace])
    fig.update_layout(
        template="plotly_dark", showlegend=False, height=560,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def timeline_figure(df: pd.DataFrame) -> go.Figure:
    """Burbujas animadas por dia: el fraude se enciende a lo largo del tiempo."""
    n_legit = int((df["is_fraud"] == 0).sum())
    legit = df[df["is_fraud"] == 0].sample(min(4000, n_legit), random_state=42)
    fraud = df[df["is_fraud"] == 1]
    anim = pd.concat([legit, fraud]).sort_values("day")

    fig = px.scatter(
        anim, x="amount_log", y="anomaly_score", animation_frame="day",
        color="clase", size="amount", size_max=28,
        color_discrete_map={"Legitima": LEGIT_COLOR, "Fraude": FRAUD_COLOR},
        hover_data={"type": True, "amount": ":.0f", "day": False, "amount_log": False},
        labels={"amount_log": "Monto (escala log)", "anomaly_score": "Score de anomalia"},
        range_x=[anim["amount_log"].min() - 0.5, anim["amount_log"].max() + 0.5],
        range_y=[anim["anomaly_score"].min() - 0.02, anim["anomaly_score"].max() + 0.02],
    )
    fig.update_layout(
        template="plotly_dark", height=560, legend_title_text="",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(11,16,32,0.6)",
    )
    return fig


def heatmap_figure(df: pd.DataFrame) -> go.Figure:
    """Intensidad de fraude por hora del dia y tipo de transaccion."""
    fraud = df[df["is_fraud"] == 1]
    pivot = (
        fraud.pivot_table(index="type", columns="hour", values="is_fraud", aggfunc="sum", fill_value=0)
        .reindex(columns=range(24), fill_value=0)
    )
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values, x=[f"{h:02d}h" for h in pivot.columns], y=pivot.index,
            colorscale="Inferno", colorbar=dict(title="Fraudes"),
        )
    )
    fig.update_layout(
        template="plotly_dark", height=360, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_context(df: pd.DataFrame) -> None:
    st.subheader("¿Que datos estamos viendo?")
    st.markdown(
        "**PaySim** es un dataset *simulado* de transacciones de dinero movil, generado a partir "
        "de registros reales de un servicio en Africa. Es simulado por privacidad, pero conserva "
        "los patrones reales de fraude. Origen: [Kaggle · ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transacciones totales", f"{FULL_ROWS:,}")
    c2.metric("Periodo simulado", "30 dias")
    c3.metric("Fraudes reales", f"{TOTAL_FRAUD:,}", help="~0.13% del total: muy desbalanceado.")
    c4.metric("Tipos con fraude", "2", help="Solo TRANSFER y CASH_OUT.")

    st.info(
        f"Esta app muestra una **muestra representativa de {len(df):,} transacciones** "
        f"(todos los {int(df['is_fraud'].sum()):,} fraudes + una muestra de las legitimas) "
        "para que sea ligera. El pipeline completo procesa los 6.36M reales en Databricks.",
        icon="ℹ️",
    )

    st.markdown("### 📋 Esquema: que significa cada columna")
    st.dataframe(
        pd.DataFrame(SCHEMA, columns=["Columna", "Tipo", "Significado"]),
        use_container_width=True, hide_index=True,
    )

    st.markdown("### 💸 Tipos de transaccion")
    cols = st.columns(len(TYPES))
    for col, (name, desc, is_risky) in zip(cols, TYPES):
        flag = "🔴 con fraude" if is_risky else "🟢 sin fraude"
        col.markdown(
            f"<div class='card'><b>{name}</b><br><span style='color:#9fb0d0'>{desc}</span>"
            f"<br><small>{flag}</small></div>",
            unsafe_allow_html=True,
        )

    st.markdown("### 🚨 ¿Que es una transaccion fraudulenta aqui?")
    st.markdown(
        "Un agente malicioso toma el control de una cuenta e intenta **vaciarla**: primero hace un "
        "**TRANSFER** del dinero a una cuenta que controla, y luego un **CASH_OUT** para sacar el "
        "efectivo del sistema. Por eso el fraude solo aparece en esos dos tipos. La pista tipica: "
        "los **saldos no cuadran** despues de la operacion."
    )

    st.markdown("### ⚙️ ¿Como funciona todo por detras?")
    st.graphviz_chart(pipeline_graph(), use_container_width=True)
    st.markdown(
        "- **Bronze**: guardamos el CSV crudo tal cual, con metadata de trazabilidad.\n"
        "- **Silver**: limpiamos (nombres a snake_case, quitamos duplicados, validamos saldos).\n"
        "- **Gold**: construimos *features* y filtramos a TRANSFER/CASH_OUT (donde vive el fraude).\n"
        "- **Isolation Forest**: un modelo NO supervisado que **aisla** los puntos raros. "
        "Se entrena **sin ver la etiqueta** `isFraud` y le pone a cada transaccion un "
        "`anomaly_score` (mayor = mas raro).\n"
        "- **Evaluacion**: recien al final comparamos con el fraude real para medir que tan bien lo detecta."
    )

    with st.expander("🔧 Las columnas que calculamos (features del modelo)"):
        st.dataframe(
            pd.DataFrame(FEATURES_DOC, columns=["Columna", "Que significa"]),
            use_container_width=True, hide_index=True,
        )


def main() -> None:
    st.markdown('<div class="hero">🕵️ Radar de Fraude</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub">Explora visualmente las transacciones sospechosas de PaySim. '
        "Empieza en <b>Contexto y datos</b> para entender de que se trata.</p>",
        unsafe_allow_html=True,
    )

    if not DATA_PATH.exists():
        st.error(f"No se encontro {DATA_PATH}. Corre `export_app_data` y coloca el Parquet en app/data/.")
        st.stop()

    df = load_data(DATA_PATH)

    total = len(df)
    n_fraud = int(df["is_fraud"].sum())
    monto_fraude = float(df.loc[df["is_fraud"] == 1, "amount"].sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Transacciones (muestra)", f"{total:,}")
    k2.metric("Fraudes", f"{n_fraud:,}")
    k3.metric("Monto en fraude", f"${monto_fraude/1e6:,.1f}M")
    k4.metric("Tipos afectados", df.loc[df["is_fraud"] == 1, "type"].nunique())

    tab_ctx, tab_net, tab_time, tab_heat, tab_explore = st.tabs(
        ["📖 Contexto y datos", "🌐 Red de fraude", "⏱️ Linea de tiempo", "🔥 Mapa de calor", "🔎 Explorador"]
    )

    with tab_ctx:
        render_context(df)

    with tab_net:
        st.subheader("Flujo de dinero entre cuentas")
        st.caption(
            "Cada punto es una cuenta; cada linea, una transaccion fraudulenta que conecta un origen "
            "con un destino. Los nodos mas grandes/brillantes participan en mas transacciones."
        )
        with st.expander("¿Que estoy viendo y por que importa?"):
            st.markdown(
                "El fraude no es aleatorio: forma **cadenas**. Una cuenta recibe un TRANSFER robado y "
                "enseguida hace CASH_OUT. Al dibujar quien envia a quien, aparecen esos **anillos de "
                "lavado**. Pasa el cursor por un nodo para ver cuantas conexiones tiene."
            )
        max_edges = st.slider("Transacciones a graficar (las de mayor monto)", 30, 300, 120, 10)
        st.plotly_chart(network_figure(df[df["is_fraud"] == 1], max_edges), use_container_width=True)

    with tab_time:
        st.subheader("El fraude a lo largo de 30 dias")
        st.caption("Cada burbuja es una transaccion. Eje X = monto (log), eje Y = que tan anomala es.")
        with st.expander("¿Como leer este grafico?"):
            st.markdown(
                "Pulsa **▶** para avanzar dia a dia. En **rojo** el fraude, en **azul** lo legitimo. "
                "Fijate como el fraude tiende a ubicarse **arriba** (score de anomalia alto) y en montos "
                "grandes: justo lo que el modelo aprende a separar sin conocer la etiqueta."
            )
        st.plotly_chart(timeline_figure(df), use_container_width=True)

    with tab_heat:
        st.subheader("¿A que hora golpea el fraude?")
        st.caption("Conteo de fraudes por hora del dia (0-23) y tipo de transaccion.")
        with st.expander("¿Que buscar aqui?"):
            st.markdown(
                "Las zonas mas claras concentran mas fraude. Compara TRANSFER vs CASH_OUT y observa si "
                "hay horas 'calientes'. En datos reales esto ayuda a decidir cuando reforzar el monitoreo."
            )
        st.plotly_chart(heatmap_figure(df), use_container_width=True)

    with tab_explore:
        st.subheader("Explora las transacciones mas anomalas")
        st.caption("Ordenadas por score de anomalia. La barra muestra que tan 'rara' considera cada una el modelo.")
        with st.expander("¿Que significan las columnas?"):
            st.markdown(
                "- **anomaly_score**: que tan rara es (mayor = mas sospechosa).\n"
                "- **is_anomaly**: 1 si el modelo la marca como sospechosa.\n"
                "- **is_fraud**: la verdad real (solo para comparar). Un 1 en is_fraud que el modelo "
                "tambien marco es un acierto; un 1 real que no marco, se le escapo."
            )
        types = sorted(df["type"].unique().tolist())
        chosen = st.multiselect("Tipo", types, default=types)
        only_fraud = st.toggle("Mostrar solo fraude real", value=False)

        view = df[df["type"].isin(chosen)]
        if only_fraud:
            view = view[view["is_fraud"] == 1]

        top = view.sort_values("anomaly_score", ascending=False).head(50)
        st.dataframe(
            top[["step", "type", "amount", "anomaly_score", "is_anomaly", "is_fraud"]],
            use_container_width=True, hide_index=True,
            column_config={
                "anomaly_score": st.column_config.ProgressColumn(
                    "Score", min_value=float(df["anomaly_score"].min()),
                    max_value=float(df["anomaly_score"].max()), format="%.3f",
                ),
                "amount": st.column_config.NumberColumn("Monto", format="$%.0f"),
            },
        )


if __name__ == "__main__":
    main()
