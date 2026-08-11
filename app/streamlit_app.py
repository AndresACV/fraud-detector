"""Radar de Fraude — explorador visual e interactivo de transacciones PaySim.

No es un tablero de metricas de ML: es una forma visual de *ver* el fraude.
Lee la muestra `data/scored_sample.parquet` (exportada de gold.scored), por lo que
funciona igual en local (`streamlit run`) y como Databricks App.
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
        labels={"amount_log": "Monto (log)", "anomaly_score": "Score de anomalia"},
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


def main() -> None:
    st.markdown('<div class="hero">🕵️ Radar de Fraude</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub">Explora visualmente las transacciones sospechosas de PaySim. '
        "El modelo marca anomalias sin conocer la etiqueta real.</p>",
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
    k1.metric("Transacciones", f"{total:,}")
    k2.metric("Fraudes", f"{n_fraud:,}")
    k3.metric("Monto en fraude", f"${monto_fraude/1e6:,.1f}M")
    k4.metric("Tipos afectados", df.loc[df["is_fraud"] == 1, "type"].nunique())

    tab_net, tab_time, tab_heat, tab_explore = st.tabs(
        ["🌐 Red de fraude", "⏱️ Linea de tiempo", "🔥 Mapa de calor", "🔎 Explorador"]
    )

    with tab_net:
        st.subheader("Flujo de dinero entre cuentas")
        st.caption(
            "Cada nodo es una cuenta; cada linea, una transaccion fraudulenta. "
            "El patron clasico: TRANSFER seguido de CASH_OUT para vaciar la cuenta."
        )
        max_edges = st.slider("Transacciones a graficar (las de mayor monto)", 30, 300, 120, 10)
        st.plotly_chart(network_figure(df[df["is_fraud"] == 1], max_edges), use_container_width=True)

    with tab_time:
        st.subheader("El fraude a lo largo de 30 dias")
        st.caption("Pulsa el boton de play para ver como aparecen las transacciones dia a dia. En rojo, el fraude.")
        st.plotly_chart(timeline_figure(df), use_container_width=True)

    with tab_heat:
        st.subheader("A que hora golpea el fraude")
        st.caption("Conteo de fraudes por hora del dia y tipo de transaccion.")
        st.plotly_chart(heatmap_figure(df), use_container_width=True)

    with tab_explore:
        st.subheader("Explora las transacciones mas anomalas")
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
