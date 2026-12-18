import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Model Evaluation | WasteWise AI",
    page_icon="⚙️",
    layout="wide"
)

# Uncomment once sidebar.py is created:
# from sidebar import render_sidebar
# render_sidebar()

MODEL_PATH = "models/best_model.joblib"
REPORT_PATH = "reports/model_comparison.csv"

# ==================================================
# THEME (UNCHANGED PALETTE & TYPOGRAPHY)
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F5F8F6;
}

.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #173B2D;
}

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: #103B35;
}

[data-testid="stSidebar"] * {
    color: white;
}

[data-testid="stSidebar"] a:hover {
    color: #A7E8C5;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E5EEE8;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}

.metric-label {
    color: #718579;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #173B2D;
    font-size: 27px;
    font-weight: 800;
    margin-top: 7px;
}

.metric-sub {
    color: #14795F;
    font-size: 12px;
    font-weight: 600;
    margin-top: 4px;
}

.section-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E5EEE8;
    margin-bottom: 18px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD MODEL AND REPORT
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_report():
    return pd.read_csv(REPORT_PATH)

st.title("⚙️ Model Evaluation")
st.caption("Validation performance, error diagnostics, and feature importance of trained machine learning models.")

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Please train the model first.")
    st.stop()

if not os.path.exists(REPORT_PATH):
    st.error("Model comparison report not found.")
    st.stop()

model = load_model()
report = load_report()

required_columns = {"Model", "MAE", "RMSE", "R2"}

if not required_columns.issubset(report.columns):
    st.error("The model comparison report is missing required columns.")
    st.stop()

report["Model"] = report["Model"].astype(str).str.strip()

for col in ["MAE", "RMSE", "R2"]:
    report[col] = pd.to_numeric(report[col], errors="coerce")

report = report.dropna(subset=["MAE", "RMSE", "R2"]).reset_index(drop=True)

if report.empty:
    st.error("No valid model evaluation results are available.")
    st.stop()

# Rank models by MAE (1 = lowest error)
report = report.sort_values(by="MAE", ascending=True).reset_index(drop=True)
report["Rank"] = report.index + 1
report["RMSE/MAE Ratio"] = (report["RMSE"] / report["MAE"]).round(3)

# ==================================================
# IDENTIFY ACTIVE MODEL & EXTRACT FEATURE IMPORTANCES
# ==================================================

estimator = model
feature_names = None

if hasattr(model, "named_steps"):
    # Find final estimator
    if "model" in model.named_steps:
        estimator = model.named_steps["model"]
    else:
        estimator = model.steps[-1][1]

    # Try extracting transformed feature names from preprocessor step
    for step_name, step_obj in model.named_steps.items():
        if step_obj is not estimator and hasattr(step_obj, "get_feature_names_out"):
            try:
                feature_names = list(step_obj.get_feature_names_out())
            except Exception:
                pass

if feature_names is None and hasattr(model, "feature_names_in_"):
    feature_names = list(model.feature_names_in_)

class_name = estimator.__class__.__name__

model_mapping = {
    "RandomForestRegressor": "Random Forest",
    "ExtraTreesRegressor": "Extra Trees",
    "XGBRegressor": "XGBoost",
    "GradientBoostingRegressor": "Gradient Boosting",
    "LGBMRegressor": "LightGBM",
    "DecisionTreeRegressor": "Decision Tree",
    "LinearRegression": "Linear Regression"
}

active_model = model_mapping.get(class_name, class_name)

if active_model in report["Model"].values:
    active_metrics = report[report["Model"] == active_model].iloc[0]
else:
    active_metrics = None

best_row = report.iloc[0]
best_model = best_row["Model"]
best_mae = best_row["MAE"]

# ==================================================
# MODEL PERFORMANCE OVERVIEW
# ==================================================

st.divider()
st.markdown("## 📊 Active Model Performance Overview")

if active_metrics is not None:
    rank_num = int(active_metrics["Rank"])
    total_models = len(report)
    rmse_mae_ratio = active_metrics["RMSE"] / active_metrics["MAE"]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Active Deployed Model</div>
            <div class="metric-value" style="font-size:21px;">{active_model}</div>
            <div class="metric-sub">Rank #{rank_num} of {total_models} by MAE</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Validation MAE</div>
            <div class="metric-value">{active_metrics['MAE']:.3f} kg</div>
            <div class="metric-sub">Average absolute error</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Validation RMSE</div>
            <div class="metric-value">{active_metrics['RMSE']:.3f} kg</div>
            <div class="metric-sub">RMSE/MAE ratio: {rmse_mae_ratio:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Validation R² Score</div>
            <div class="metric-value">{active_metrics['R2']:.4f}</div>
            <div class="metric-sub">{active_metrics['R2']*100:.1f}% variance explained</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    if active_model == best_model:
        st.success(
            f"**Optimal Model Deployed:** `{active_model}` achieved the lowest validation MAE "
            f"({best_mae:.4f} kg) among all evaluated candidates."
        )
    else:
        diff_mae = active_metrics["MAE"] - best_mae
        st.info(
            f"**Deployment Note:** `{active_model}` is currently deployed (+{diff_mae:.4f} kg MAE "
            f"difference compared to top-ranked `{best_model}`)."
        )
else:
    st.warning(
        f"The deployed model ({active_model}) was not found in the comparison report."
    )

st.caption(
    "These metrics represent validation set performance, not live production accuracy."
)

# ==================================================
# MODEL COMPARISON CHARTS
# ==================================================

st.divider()
st.markdown("## 📈 Compare Machine Learning Models")

tab1, tab2 = st.tabs(["Single Metric Comparison", "Error Spread & Multi-Metric View"])

green_shades = [
    "#103B35",
    "#14795F",
    "#159B78",
    "#2BB686",
    "#52C99E"
]

with tab1:
    ctrl_col1, ctrl_col2 = st.columns([1, 3])
    with ctrl_col1:
        selected_metric = st.selectbox(
            "Select evaluation metric",
            ["MAE", "RMSE", "R2"]
        )
        metric_info = {
            "MAE": "**Mean Absolute Error (kg):** Average prediction error magnitude. Lower is better.",
            "RMSE": "**Root Mean Squared Error (kg):** Penalizes large outlier misses heavily. Lower is better.",
            "R2": "**R-squared (0 to 1):** Proportion of target variance explained. Higher is better."
        }
        st.info(metric_info[selected_metric])

    with ctrl_col2:
        ascending = selected_metric != "R2"
        comparison = report.sort_values(by=selected_metric, ascending=ascending)

        fig = px.bar(
            comparison,
            x="Model",
            y=selected_metric,
            text_auto=".4f",
            color="Model",
            color_discrete_sequence=green_shades,
            title=f"{selected_metric} Across Evaluated Models",
            hover_data=["Rank", "MAE", "RMSE", "R2"]
        )

        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(family="Inter", color="#526F5D"),
            showlegend=False,
            height=400,
            margin=dict(l=20, r=20, t=55, b=30),
            xaxis=dict(showgrid=False, title=""),
            yaxis=dict(showgrid=True, gridcolor="#EDF2EE")
        )
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig_grouped = go.Figure()
    fig_grouped.add_trace(go.Bar(
        name="MAE (kg)",
        x=report["Model"],
        y=report["MAE"],
        marker_color="#103B35",
        text=report["MAE"].round(3),
        textposition="outside"
    ))
    fig_grouped.add_trace(go.Bar(
        name="RMSE (kg)",
        x=report["Model"],
        y=report["RMSE"],
        marker_color="#159B78",
        text=report["RMSE"].round(3),
        textposition="outside"
    ))
    fig_grouped.update_layout(
        barmode="group",
        title="MAE vs. RMSE Error Spread by Model",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter", color="#526F5D"),
        height=400,
        margin=dict(l=20, r=20, t=55, b=30),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#EDF2EE", title="Error (kg)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_grouped, use_container_width=True)
    st.caption(
        "Tip: A large gap between RMSE and MAE indicates occasional large prediction spikes on extreme shifts."
    )

# ==================================================
# FEATURE IMPORTANCE & MODEL INSPECTOR
# ==================================================

if hasattr(estimator, "feature_importances_"):
    st.divider()
    st.markdown("## 🧠 Feature Importance Analysis")
    st.caption(f"Top operational and environmental features driving predictions inside `{active_model}`.")

    importances = np.array(estimator.feature_importances_, dtype=float)
    if feature_names is None or len(feature_names) != len(importances):
        feature_names = [f"Feature {i+1}" for i in range(len(importances))]

    # Clean transformer prefixes like 'num__' or 'cat__'
    cleaned_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " ").title()
        for name in feature_names
    ]

    fi_df = (
        pd.DataFrame({"Feature": cleaned_names, "Importance": importances})
        .sort_values(by="Importance", ascending=True)
        .tail(10)
    )
    fi_df["Importance (%)"] = (fi_df["Importance"] * 100).round(2)

    fig_fi = px.bar(
        fi_df,
        x="Importance (%)",
        y="Feature",
        orientation="h",
        text_auto=".1f",
        color_discrete_sequence=["#14795F"],
        title=f"Top {len(fi_df)} Most Influential Features ({active_model})"
    )
    fig_fi.update_traces(texttemplate="%{x:.1f}%", textposition="outside", cliponaxis=False)
    fig_fi.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter", color="#526F5D"),
        height=380,
        margin=dict(l=20, r=40, t=55, b=30),
        xaxis=dict(showgrid=True, gridcolor="#EDF2EE", title="Relative Importance (%)"),
        yaxis=dict(showgrid=False, title="")
    )
    st.plotly_chart(fig_fi, use_container_width=True)

# ==================================================
# VALIDATION RESULTS TABLE & HYPERPARAMETERS
# ==================================================

st.divider()
st.markdown("## 📋 Detailed Validation Results")

display_report = report[["Rank", "Model", "MAE", "RMSE", "RMSE/MAE Ratio", "R2"]].copy()
display_report["MAE"] = display_report["MAE"].round(4)
display_report["RMSE"] = display_report["RMSE"].round(4)
display_report["R2"] = display_report["R2"].round(4)

st.dataframe(
    display_report,
    use_container_width=True,
    hide_index=True
)

with st.expander("🔍 Inspect Active Model Hyperparameters"):
    if hasattr(estimator, "get_params"):
        params = estimator.get_params()