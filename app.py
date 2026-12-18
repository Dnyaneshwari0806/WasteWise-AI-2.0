
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib
import os

# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="WasteWise AI | Dashboard",
    page_icon="🌱",
    layout="wide"
)

HISTORY_FILE = "data/prediction_history.csv"
MODEL_FILE = "models/best_model.joblib"
REPORT_FILE = "reports/model_comparison.csv"


# ==================================================
# CSS
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F5F8F6;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #103B35;
    border-right: 1px solid #1C5047;
}

[data-testid="stSidebar"] * {
    color: #EAF5F0;
}

[data-testid="stSidebar"] h1 {
    color: white;
    font-weight: 800;
}

[data-testid="stSidebar"] p {
    color: #B9D4CB;
}

[data-testid="stSidebar"] hr {
    border-color: #315D53;
}

h1, h2, h3 {
    color: #183D34;
    font-weight: 700;
}

p {
    color: #71827B;
}

[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border: 1px solid #E3ECE6;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(20,70,50,0.04);
}

[data-testid="stMetricLabel"] {
    color: #71877C;
    font-size: 13px;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #145B43;
    font-weight: 800;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border: 1px solid #E3ECE6;
    border-radius: 15px;
}

.stButton > button {
    background: #159B78;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button:hover {
    background: #10785F;
    color: white;
}

hr {
    border-color: #E1EAE5;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data(ttl=30)
def load_history():

    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame()

    try:
        data = pd.read_csv(HISTORY_FILE)

        required = [
            "meals_served",
            "predicted_food_waste_kg"
        ]

        if not all(c in data.columns for c in required):
            return pd.DataFrame()

        for col in required:
            data[col] = pd.to_numeric(
                data[col], errors="coerce"
            )

        data = data.dropna(subset=required)

        if all(c in data.columns for c in ["year", "month", "day"]):

            for col in ["year", "month", "day"]:
                data[col] = pd.to_numeric(
                    data[col], errors="coerce"
                )

            data["date"] = pd.to_datetime(
                data[["year", "month", "day"]],
                errors="coerce"
            )

        return data

    except Exception as e:
        st.error(f"History loading error: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=60)
def load_model_report():

    if not os.path.exists(REPORT_FILE):
        return pd.DataFrame()

    try:
        report = pd.read_csv(REPORT_FILE)

        required = ["Model", "MAE", "RMSE", "R2"]

        if not all(c in report.columns for c in required):
            return pd.DataFrame()

        for col in ["MAE", "RMSE", "R2"]:
            report[col] = pd.to_numeric(
                report[col], errors="coerce"
            )

        return report.dropna(subset=required)

    except Exception:
        return pd.DataFrame()


@st.cache_resource
def load_trained_model():

    if not os.path.exists(MODEL_FILE):
        return None

    return joblib.load(MODEL_FILE)


df = load_history()
report = load_model_report()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:
    st.divider()

    st.markdown(
        "<h1 style='font-size:25px;'>🌱 WasteWise AI</h1>",
        unsafe_allow_html=True
    )

    st.caption("SMART FOOD WASTE INTELLIGENCE")
    st.divider()


    st.markdown("### About")
    st.caption(
        "AI-powered food waste prediction "
        "and sustainability monitoring."
    )

    st.divider()
    st.caption("WasteWise AI 2.0")


# ==================================================
# KITCHEN OVERVIEW
# ==================================================

st.markdown("### Kitchen Overview")

if not df.empty:

    total_predictions = len(df)
    total_meals = df["meals_served"].sum()
    total_waste = df["predicted_food_waste_kg"].sum()

    average_waste = df[
        "predicted_food_waste_kg"
    ].mean()

    average_per_meal = (
        total_waste / total_meals * 1000
        if total_meals > 0 else 0
    )

else:
    total_predictions = 0
    total_meals = 0
    total_waste = 0
    average_waste = 0
    average_per_meal = 0


k1, k2, k3, k4 = st.columns(4)

with k1:
    st.metric("Total Predicted Waste", f"{total_waste:,.2f} kg")

with k2:
    st.metric("Total Meals Served", f"{total_meals:,.0f}")

with k3:
    st.metric("Average Waste Per Meal", f"{average_per_meal:.1f} g")

with k4:
    st.metric("Total Predictions", f"{total_predictions:,}")


st.write("")

# ==================================================
# PREDICTED WASTE TREND
# ==================================================

trend_col, category_col = st.columns(
    [1.6, 1],
    gap="medium"
)

with trend_col:

    with st.container(border=True):

        st.markdown("### 📈 Predicted Waste Trend")
        st.caption("Daily predicted food waste over time.")

        if not df.empty and "date" in df.columns:

            trend = df.dropna(subset=["date"]).copy()

            trend = trend.groupby("date")[
                "predicted_food_waste_kg"
            ].sum().reset_index()

            trend = trend.sort_values("date")

            if not trend.empty:

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=trend["date"],
                        y=trend["predicted_food_waste_kg"],
                        mode="lines",
                        line=dict(
                            color="#20A995",
                            width=3,
                            shape="spline"
                        ),
                        fill="tozeroy",
                        fillcolor="rgba(32,169,149,0.13)",
                        hovertemplate=(
                            "%{x|%d %b %Y}<br>"
                            "Predicted Waste: %{y:.2f} kg"
                            "<extra></extra>"
                        )
                    )
                )

                fig.update_layout(
                    height=300,
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    margin=dict(l=10, r=10, t=15, b=10),
                    showlegend=False,
                    xaxis=dict(showgrid=False, title=None),
                    yaxis=dict(
                        title="Waste (kg)",
                        showgrid=True,
                        gridcolor="#EDF2EF",
                        zeroline=False
                    ),
                    font=dict(
                        family="Inter",
                        color="#657A70"
                    )
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

            else:
                st.info("No valid prediction dates available.")

        else:
            st.info("Generate predictions to view the trend.")


# ==================================================
# CATEGORY DISTRIBUTION
# ==================================================

with category_col:

    with st.container(border=True):

        st.markdown("### 🗂️ Waste Categories")
        st.caption("Predicted waste by category.")

        if not df.empty and "waste_category" in df.columns:

            category_data = df.groupby(
                "waste_category"
            )["predicted_food_waste_kg"].sum().sort_values(
                ascending=True
            )

            fig_category = go.Figure()

            fig_category.add_trace(
                go.Bar(
                    x=category_data.values,
                    y=category_data.index,
                    orientation="h",
                    marker_color="#20A995",
                    hovertemplate=(
                        "%{y}<br>"
                        "Predicted Waste: %{x:.2f} kg"
                        "<extra></extra>"
                    )
                )
            )

            fig_category.update_layout(
                height=300,
                paper_bgcolor="white",
                plot_bgcolor="white",
                margin=dict(l=10, r=10, t=15, b=10),
                xaxis_title="Waste (kg)",
                yaxis_title=None,
                showlegend=False,
                xaxis=dict(
                    showgrid=True,
                    gridcolor="#EDF2EF"
                ),
                yaxis=dict(showgrid=False),
                font=dict(
                    family="Inter",
                    color="#657A70"
                )
            )

            st.plotly_chart(
                fig_category,
                use_container_width=True,
                config={"displayModeBar": False}
            )

        else:
            st.info("Waste category information unavailable.")

# ==================================================
# DYNAMIC SUSTAINABILITY INSIGHTS
# ==================================================

st.write("")
st.markdown("### 🌿 Sustainability Insights")

insight1, insight2, insight3 = st.columns(3)

if not df.empty:

    latest = df.iloc[-1]

    latest_meals = latest["meals_served"]
    latest_waste = latest["predicted_food_waste_kg"]

    latest_per_meal = (
        latest_waste / latest_meals * 1000
        if latest_meals > 0 else 0
    )

    historical_average = df[
        "predicted_food_waste_kg"
    ].mean()

    difference = latest_waste - historical_average

    with insight1:

        with st.container(border=True):

            st.markdown("#### 🍽️ Latest Assessment")

            st.metric(
                "Waste Per Meal",
                f"{latest_per_meal:.1f} g"
            )

            if latest_per_meal >= 150:
                st.warning(
                    "High application-defined waste level. "
                    "Review preparation and demand."
                )
            elif latest_per_meal >= 100:
                st.info(
                    "Moderate application-defined waste level. "
                    "Monitor daily operations."
                )
            else:
                st.success(
                    "Relatively low application-defined "
                    "waste level."
                )

    with insight2:

        with st.container(border=True):

            st.markdown("#### 📊 Historical Comparison")

            st.metric(
                "Historical Average",
                f"{historical_average:.2f} kg"
            )

            if difference > 0:
                st.warning(
                    f"Latest prediction is {difference:.2f} kg "
                    "above the historical average."
                )
            elif difference < 0:
                st.success(
                    f"Latest prediction is {abs(difference):.2f} kg "
                    "below the historical average."
                )
            else:
                st.info(
                    "Latest prediction equals the historical average."
                )

    with insight3:

        with st.container(border=True):

            st.markdown("#### ♻️ Improvement Focus")

            if "waste_category" in df.columns:

                category_totals = df.groupby(
                    "waste_category"
                )["predicted_food_waste_kg"].sum()

                highest_category = category_totals.idxmax()

                st.metric(
                    "Highest Predicted Category",
                    str(highest_category)
                )

                st.write(
                    "Review this category's preparation, "
                    "serving and measurement practices."
                )

            else:

                st.info(
                    "Record waste categories to identify "
                    "the main improvement area."
                )

    st.caption(
        "These insights are based on model predictions, not "
        "independently measured food waste. The per-meal "
        "assessment thresholds are application-defined heuristics."
    )

else:

    with insight1:
        st.info("Generate predictions to see the latest assessment.")

    with insight2:
        st.info("Historical comparisons will appear after predictions.")

    with insight3:
        st.info("Category insights require prediction history.")

# ==================================================
# MODEL PERFORMANCE
# ==================================================

# Load deployed model
trained_model = load_trained_model()
active_model_name = None
model_row = pd.DataFrame()

if trained_model is not None:

    if hasattr(trained_model, "named_steps"):
        estimator = trained_model.named_steps["model"]
    else:
        estimator = trained_model

    model_name_mapping = {
        "RandomForestRegressor": "Random Forest",
        "ExtraTreesRegressor": "Extra Trees",
        "XGBRegressor": "XGBoost"
    }

    active_model_name = model_name_mapping.get(
        type(estimator).__name__,
        type(estimator).__name__
    )

    if not report.empty:
        model_row = report[
            report["Model"].astype(str).str.strip().str.casefold()
            == active_model_name.strip().casefold()
        ]

# Validation Performance
heading_col, active_col = st.columns([2, 1])

with heading_col:
    st.markdown("### 📊 Model Performance")

with active_col:
    if active_model_name:
        st.markdown(
            f"<div style='text-align:right;padding-top:8px;'>"
            f"<span style='background:#E5F3EC;color:#14795F;"
            f"padding:6px 12px;border-radius:20px;font-size:13px;"
            f"font-weight:600;'>● Active: {active_model_name}</span>"
            f"</div>",
            unsafe_allow_html=True
        )

if not model_row.empty:

    metrics = model_row.iloc[0]

    m1, m2, m3 = st.columns(3, gap="medium")

    with m1:
        st.metric("MAE", f"{metrics['MAE']:.3f} kg")

    with m2:
        st.metric("RMSE", f"{metrics['RMSE']:.3f} kg")

    with m3:
        st.metric("R² Score", f"{metrics['R2']:.4f}")

    st.caption(
        "Validation metrics are calculated on held-out data. "
        "They are not live prediction accuracy measurements."
    )

else:
    st.warning(
        "Validation metrics unavailable. Check the deployed model "
        "and reports/model_comparison.csv."
    )


# ==================================================
# INTERACTIVE MODEL COMPARISON
# ==================================================

st.markdown("### 📈 Interactive Model Comparison")

if not report.empty:
    chart_col1, chart_col2, chart_col3 = st.columns(3)

    with chart_col1:
        selected_metric = st.selectbox(
            "Performance Metric",
            ["MAE", "RMSE", "R2"],
            format_func=lambda value: {
                "MAE": "MAE (Lower is better)",
                "RMSE": "RMSE (Lower is better)",
                "R2": "R² Score (Higher is better)"
            }[value],
            key="comparison_metric"
        )

    with chart_col2:
        chart_orientation = st.selectbox(
            "Chart Orientation",
            ["Horizontal", "Vertical"],
            key="comparison_orientation"
        )

    with chart_col3:
        sort_order = st.selectbox(
            "Sort Models",
            ["Best to Worst", "Worst to Best"],
            key="comparison_sort"
        )

    show_labels = st.checkbox(
        "Show values on chart",
        value=True,
        key="comparison_labels"
    )

    chart_data = report.copy()
    chart_data["Model"] = chart_data["Model"].astype(str)
    chart_data[selected_metric] = pd.to_numeric(
        chart_data[selected_metric], errors="coerce"
    )
    chart_data = chart_data.dropna(subset=["Model", selected_metric])

    # Lower MAE/RMSE is better; higher R² is better.
    ascending = selected_metric != "R2"
    if sort_order == "Worst to Best":
        ascending = not ascending

    chart_data = chart_data.sort_values(
        by=selected_metric,
        ascending=ascending
    )

    bar_colors = [
        "#14795F"
        if active_model_name and model.strip().casefold()
        == active_model_name.strip().casefold()
        else "#A8CFC1"
        for model in chart_data["Model"]
    ]

    fig = go.Figure()

    if chart_orientation == "Horizontal":
        fig.add_trace(go.Bar(
            x=chart_data[selected_metric],
            y=chart_data["Model"],
            orientation="h",
            marker_color=bar_colors,
            text=chart_data[selected_metric].round(4) if show_labels else None,
            textposition="outside" if show_labels else "none",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>" + selected_metric + ": %{x:.4f}"
                + "<extra></extra>"
            )
        ))
        fig.update_xaxes(title=("R² Score" if selected_metric == "R2" else f"{selected_metric} (kg)"))
        fig.update_yaxes(title=None, autorange="reversed")
    else:
        fig.add_trace(go.Bar(
            x=chart_data["Model"],
            y=chart_data[selected_metric],
            marker_color=bar_colors,
            text=chart_data[selected_metric].round(4) if show_labels else None,
            textposition="outside" if show_labels else "none",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{x}</b><br>" + selected_metric + ": %{y:.4f}"
                + "<extra></extra>"
            )
        ))
        fig.update_yaxes(title=("R² Score" if selected_metric == "R2" else f"{selected_metric} (kg)"))
        fig.update_xaxes(title=None)

    fig.update_layout(
        height=420,
        template="plotly_white",
        showlegend=False,
        margin=dict(l=25, r=45, t=30, b=35),
        font=dict(family="Inter", color="#31564C"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(showgrid=(chart_orientation == "Horizontal"), gridcolor="#E8EFEB", zeroline=False),
        yaxis=dict(showgrid=(chart_orientation == "Vertical"), gridcolor="#E8EFEB", zeroline=False)
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": True,
            "displaylogo": False,
            "scrollZoom": True
        }
    )

    st.caption(
        "🟢 Dark green = active deployed model | Light green = other models. "
        "MAE and RMSE are measured in kg."
    )

    with st.expander("View Detailed Model Comparison"):
        st.dataframe(
            chart_data[["Model", "MAE", "RMSE", "R2"]].style.format({
                "MAE": "{:.3f}",
                "RMSE": "{:.3f}",
                "R2": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )
else:
    st.warning(
        "Model comparison report not found. "
        "Check reports/model_comparison.csv."
    )


# ==================================================
# RECENT PREDICTION ACTIVITY
# ==================================================

st.write("")

with st.container(border=True):

    st.markdown("### 📋 Recent Prediction Activity")
    st.caption("Latest recorded prediction history.")

    if not df.empty:

        recent = df.tail(8).iloc[::-1].copy()

        if "date" in recent.columns:
            recent["Date"] = recent["date"].dt.strftime("%d-%m-%Y")
        else:
            recent["Date"] = "Not available"

        recent = recent.rename(
            columns={
                "meals_served": "Meals Served",
                "predicted_food_waste_kg": "Predicted Waste (kg)",
                "waste_category": "Waste Category"
            }
        )

        display_columns = [
            col for col in [
                "Date",
                "Meals Served",
                "Waste Category",
                "Predicted Waste (kg)"
            ]
            if col in recent.columns
        ]

        st.dataframe(
            recent[display_columns],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No prediction history available. "
            "Generate your first prediction."
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "🌱 WasteWise AI 2.0 | AI-Powered Food Waste Intelligence Platform"
)
