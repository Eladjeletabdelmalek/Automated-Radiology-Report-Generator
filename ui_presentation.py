import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Fine-tuning review", layout="wide")

DIR = "outputs/benchmark"
NAMES = {"bert": "BERTScore", "rougeL": "ROUGE-L", "meteor": "METEOR", "S": "S score"}
ZERO, TUNED = "Zero-shot", "Fine-tuned"
COLORS = {ZERO: "#94A3B8", TUNED: "#0EA5A4"}


@st.cache_data
def load(name):
    return pd.read_csv(f"{DIR}/{name}.csv")


try:
    zs_summary = load("zero_shot_metrics_summary")
    ft_summary = load("new_metrics_summary")
    zs = load("zero_shot_metrics_per_sample")
    ft = load("new_metrics_per_sample")
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Run the app from the project root.")
    st.stop()

metrics = [m for m in NAMES if m in zs.columns and m in ft.columns]
common = sorted(set(zs["model"]) & set(ft["model"]))
if not metrics or not common:
    st.error("The two per-sample files share no metrics or no model names. Check their columns.")
    st.stop()

with st.sidebar:
    st.header("Filters")
    models = st.multiselect("Models", common, default=common)
    main = st.selectbox("Rank models by", metrics, format_func=NAMES.get,
                        index=len(metrics) - 1)
if not models:
    st.info("Select at least one model.")
    st.stop()

data = pd.concat([zs.assign(stage=ZERO), ft.assign(stage=TUNED)], ignore_index=True)
data = data[data["model"].isin(models)]
means = data.groupby(["model", "stage"])[metrics].mean()
before = means.xs(ZERO, level="stage")
after = means.xs(TUNED, level="stage")
delta = after - before
order = after[main].sort_values(ascending=False).index.tolist()
best = order[0]


def show(fig, height=420):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.12, title=None))
    st.plotly_chart(fig, width="stretch")


# ---------- Headline ----------
st.title(f"{best} leads after fine-tuning")
st.caption(f"Ranked by mean {NAMES[main]}. Deltas compare each model with its own zero-shot run.")

for col, m in zip(st.columns(len(metrics)), metrics):
    col.metric(NAMES[m], f"{after.loc[best, m]:.3f}",
               f"{delta.loc[best, m]:+.3f} vs zero-shot", border=True)

overview, gains, spread, samples, raw = st.tabs(
    ["Before and after", "Gains", "Score spread", "Sample explorer", "Raw data"])

# ---------- Before and after: dumbbell per metric ----------
with overview:
    cols = st.columns(2)
    for i, m in enumerate(metrics):
        fig = go.Figure()
        for model in order:
            fig.add_scatter(x=[before.loc[model, m], after.loc[model, m]], y=[model, model],
                            mode="lines", line=dict(color="#CBD5E1", width=4),
                            showlegend=False, hoverinfo="skip")
        for stage, table in ((ZERO, before), (TUNED, after)):
            fig.add_scatter(x=table.loc[order, m], y=order, name=stage, mode="markers",
                            marker=dict(size=15, color=COLORS[stage]),
                            hovertemplate="%{y}: %{x:.4f}")
        fig.update_layout(title=NAMES[m])
        fig.update_yaxes(autorange="reversed")
        with cols[i % 2]:
            show(fig, 300)

    st.subheader("Leaderboard")
    board = after.loc[order].rename(columns=NAMES)
    st.dataframe(board.style.format("{:.4f}").highlight_max(color="#0EA5A455"), width="stretch")

# ---------- Gains ----------
with gains:
    change = delta.loc[order].rename(columns=NAMES)
    fig = px.imshow(change, text_auto="+.3f", aspect="auto",
                    color_continuous_scale="RdBu", color_continuous_midpoint=0)
    fig.update_layout(title="Absolute change from zero-shot (blue is better)")
    show(fig, 130 + 70 * len(order))
    st.markdown("Relative change (%)")
    relative = (delta / before.where(before != 0) * 100).loc[order].rename(columns=NAMES)
    st.dataframe(relative.style.format("{:+.1f}%", na_rep="n/a"), width="stretch")

# ---------- Distributions ----------
with spread:
    m = st.radio("Metric", metrics, format_func=NAMES.get, horizontal=True, key="spread")
    fig = px.box(data, x="model", y=m, color="stage", color_discrete_map=COLORS,
                 category_orders={"model": order, "stage": [ZERO, TUNED]},
                 labels={m: NAMES[m], "model": ""})
    show(fig, 480)
    st.caption("Means can hide failures. A long lower tail shows samples the model still gets wrong.")

# ---------- Per-sample comparison ----------
with samples:
    c1, c2 = st.columns(2)
    model = c1.selectbox("Model", order)
    m = c2.selectbox("Metric", metrics, format_func=NAMES.get, key="sample")
    a = zs[zs["model"] == model].reset_index(drop=True)
    b = ft[ft["model"] == model].reset_index(drop=True)
    key = next((k for k in ("sample_id", "id", "image_id", "image", "index")
                if k in a.columns and k in b.columns), None)
    if key is None:
        a, b, key = a.assign(row=a.index), b.assign(row=b.index), "row"
        st.warning("No ID column found, so samples are paired by row order.")
    pairs = a.merge(b, on=key, suffixes=(" (zero-shot)", " (fine-tuned)"))
    pairs["change"] = pairs[f"{m} (fine-tuned)"] - pairs[f"{m} (zero-shot)"]

    k1, k2, k3 = st.columns(3)
    k1.metric("Improved", f"{(pairs['change'] > 0).mean():.0%}")
    k2.metric("Worse", f"{(pairs['change'] < 0).mean():.0%}")
    k3.metric("Samples compared", len(pairs))

    fig = px.scatter(pairs, x=f"{m} (zero-shot)", y=f"{m} (fine-tuned)", hover_data=[key],
                     color="change", color_continuous_scale="RdBu", color_continuous_midpoint=0)
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color="#94A3B8"))
    fig.update_layout(title="Points above the line improved")
    show(fig, 500)

    st.markdown("Biggest regressions")
    st.dataframe(pairs.nsmallest(10, "change"), width="stretch", hide_index=True)

# ---------- Raw ----------
with raw:
    for label, df in (("Zero-shot summary", zs_summary), ("Fine-tuned summary", ft_summary),
                      ("Zero-shot per sample", zs), ("Fine-tuned per sample", ft)):
        with st.expander(f"{label} ({len(df)} rows)"):
            st.dataframe(df, width="stretch", hide_index=True)