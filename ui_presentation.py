import streamlit as st 
import pandas as pd
import plotly.express as px 
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy as np 


st.set_page_config(page_title="Data Analysis App", layout="wide")
st.title("Fine Tuned Model Review")

st.markdown(""" this is a simple result review of our Model benchmarking analysis""")

### Reading Data 
zero_shot=pd.read_csv("outputs/benchmark/zero_shot_metrics_summary.csv")
fine_tuned=pd.read_csv("outputs/benchmark/new_metrics_summary.csv")
zero_shot_per_sample=pd.read_csv("outputs/benchmark/zero_shot_metrics_per_sample.csv")
fine_tuned_per_sample=pd.read_csv("outputs/benchmark/new_metrics_per_sample.csv")

st.markdown("### Zero Shot Metrics Summary")
st.dataframe(zero_shot)
st.markdown("### Fine Tuned Metrics Summary")
st.dataframe(fine_tuned)
st.markdown("### Zero Shot Metrics Per Sample")
st.dataframe(zero_shot_per_sample)
st.markdown("### Fine Tuned Metrics Per Sample")
st.dataframe(fine_tuned_per_sample)



def Barplot_models(model,title):
    metrics = ["bert", "rougeL", "meteor", "S"]
    
    # Combine both datasets
    zero_shot_data = zero_shot_per_sample.copy()
    fine_tuned_data = fine_tuned_per_sample.copy()
    
    zero_shot_data["stage"] = "zero_shot"
    fine_tuned_data["stage"] = "fine_tuned"
    
    benchmark_data = pd.concat(
        [zero_shot_data, fine_tuned_data],
        ignore_index=True
    )
    
    # Calculate average scores for each model and stage
    summary = (
        benchmark_data
        .groupby(["model", "stage"])[metrics]
        .mean()
        .reset_index()
    )
    
    # Create subplots
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "BERTScore",
            "ROUGE-L",
            "METEOR",
        ],
        vertical_spacing=0.16,
        horizontal_spacing=0.12
    )
    
    colors = {
        "zero_shot": "#64748B",
        "fine_tuned": "#38BDF8"
    }
    
    positions = [
        (1, 1), (1, 2),
        (2, 1), (2, 2)
    ]
    
    for metric, (row, col) in zip(metrics, positions):
        for stage in ["zero_shot", "fine_tuned"]:
    
            data = summary[summary["stage"] == stage]
    
            fig.add_trace(
                go.Bar(
                    x=data["model"],
                    y=data[metric],
                    name=stage.replace("_", " ").title(),
                    marker_color=colors[stage],
                    showlegend=(metric == "bert"),
                    hovertemplate=(
                        "Model: %{x}<br>"
                        f"{metric}: %{{y:.4f}}"
                        "<extra></extra>"
                    )
                ),
                row=row,
                col=col
            )
    
    fig.update_layout(
        title=title,
        template="plotly_dark",
        barmode="group",
        height=750,
        font=dict(family="Inter", size=13),
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(l=60, r=40, t=110, b=70)
    )
    
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        zeroline=False
    )
    
    fig.update_xaxes(showgrid=False)
    
    # IMPORTANT: Streamlit rendering
    st.plotly_chart(fig, use_container_width=True)

Barplot_models(zero_shot_per_sample, "Model Performance Comparison: Zero Shot")
Barplot_models(fine_tuned_per_sample, "Model Performance Comparison: Fine-Tuned")


models=[
    {
        "model_key": "qwen3.5-4b",
        "stage_label": "finetuned_best",  
        "ckpt_path": "outputs/Qwen3.5-4B_300steps/checkpoint-300",
    },
    {
        "model_key": "medgemma-1.5-4b-it",
        "stage_label": "ckpt_300_best",
        "ckpt_path": "outputs/medgemma-1.5-4b-it_500steps/checkpoint-300",
    },
    {
        "model_key": "ministral-3-3b",
        "stage_label": "ckpt_300",
        "ckpt_path": "outputs/Ministral-3-3B-Instruct-2512_350steps/checkpoint-300",
    },
]


metrics = ["bert", "rougeL", "meteor", "S"]

summary = fine_tuned_per_sample.groupby("model")[metrics].mean().reset_index()

fig = go.Figure()

for _, row in summary.iterrows():
    fig.add_trace(go.Scatterpolar(
        r=[row[m] for m in metrics],
        theta=metrics,
        fill="toself",
        name=row["model"]
    ))

fig.update_layout(
    title="Overall Model Performance",
    template="plotly_dark",
    polar=dict(
        radialaxis=dict(visible=True, range=[0, 1])
    )
)

st.plotly_chart(fig, use_container_width=True)


def parallel_coordinates_plot(data, title):

    metrics = ["bert", "rougeL", "meteor", "S"]

    # Calculate average performance for each model
    summary = (
        data.groupby("model")[metrics]
        .mean()
        .reset_index()
    )

    # Create a numerical model identifier for coloring
    summary["model_id"] = pd.Categorical(
        summary["model"]
    ).codes

    fig = px.parallel_coordinates(
        summary,
        dimensions=metrics,
        color="model_id",
        labels={
            "bert": "BERTScore",
            "rougeL": "ROUGE-L",
            "meteor": "METEOR",
            "S": "S",
            "model_id": "Model"
        },
        color_continuous_scale=px.colors.sequential.Blues,
        title=title
    )

    fig.update_layout(
        template="plotly_dark",
        height=650,
        font=dict(family="Inter", size=13),
        paper_bgcolor="#0B1120",
        margin=dict(l=80, r=80, t=100, b=60)
    )

    st.plotly_chart(fig, use_container_width=True)


parallel_coordinates_plot(
    fine_tuned_per_sample,
    "Fine-Tuned LLM Performance Profiles"
)

parallel_coordinates_plot(
    zero_shot_per_sample,
    "Zero-Shot LLM Performance Profiles"
)