import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from datetime import datetime

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Actual vs Predicted | WasteWise AI",
    page_icon="🎯",
    layout="wide"
)

# Uncomment once sidebar.py is created:
# from sidebar import render_sidebar
# render_sidebar()

HISTORY_FILE = "data/prediction_history.csv"
ACTUAL_FILE = "data/actual_waste.csv"

# ==================================================
# THEME (UNCHANGED PALETTE & TYPOGRAPHY)
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: Inter, sans-serif;
}

.stApp {
    background: #F5F8F6;
}

.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #173B2D;
}

p {
    color: #526F5D;
}

/* Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: #103B35;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] a:hover {
    color: #A7E8C5;
}

/* Metrics */
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border: 1px solid #E1EBE3;
    border-radius: 14px;
    box-shadow: 0 2px 6px rgba(23, 59, 45, 0.03);
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #14795F;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #103B35;
    color: white;
}

[data-testid="stForm"] {
    background: white;
    border: 1px solid #E1EBE3;
    border-radius: 14px;
    padding: 22px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

st.title("🎯 Actual vs Predicted Waste")
st.caption(
    "Compare machine learning predictions with actual kitchen waste measurements and track live model calibration."
)

# ==================================================
# LOAD PREDICTION HISTORY
# ==================================================

if not os.path.exists(HISTORY_FILE):
    st.warning("No prediction history found. Generate predictions first.")
    st.stop()

predictions = pd.read_csv(HISTORY_FILE)

if predictions.empty:
    st.warning("Prediction history is empty.")
    st.stop()

required = [
    "meals_served",
    "predicted_food_waste_kg"
]

if not all(col in predictions.columns for col in required):
    st.error("Required prediction columns are missing.")
    st.stop()

predictions["predicted_food_waste_kg"] = pd.to_numeric(
    predictions["predicted_food_waste_kg"], errors="coerce"
)
predictions["meals_served"] = pd.to_numeric(
    predictions["meals_served"], errors="coerce"
)

predictions = predictions.dropna(subset=required).copy()
predictions = predictions[
    (predictions["meals_served"] > 0) &
    (predictions["predicted_food_waste_kg"] >= 0)
].copy()

if predictions.empty:
    st.warning("No valid predictions available.")
    st.stop()

predictions["prediction_id"] = predictions.index

# ==================================================
# LOAD ACTUAL WASTE HISTORY
# ==================================================

os.makedirs("data", exist_ok=True)

actual_columns = [
    "prediction_id",
    "meals_served",
    "predicted_food_waste_kg",
    "actual_food_waste_kg",
    "absolute_error_kg",
    "notes"
]


def load_actual_df():
    if os.path.exists(ACTUAL_FILE) and os.path.getsize(ACTUAL_FILE) > 0:
        df = pd.read_csv(ACTUAL_FILE)
        for col in actual_columns:
            if col not in df.columns:
                df[col] = None
        return df[actual_columns]
    return pd.DataFrame(columns=actual_columns)


actual_df = load_actual_df()

# ==================================================
# ENTER ACTUAL MEASUREMENTS
# ==================================================

st.divider()
st.markdown("## 📝 Record Actual Kitchen Waste")

recorded_ids = set(
    pd.to_numeric(actual_df["prediction_id"], errors="coerce")
    .dropna()
    .astype(int)
)

available = predictions[
    ~predictions["prediction_id"].isin(recorded_ids)
].copy()

if available.empty:
    st.success(
        "All saved predictions have actual waste measurements recorded. "
        "Generate a new prediction to log additional measurements."
    )
else:
    def format_prediction(idx):
        row = available.loc[available["prediction_id"] == idx].iloc[0]
        cat_label = f" | {row['waste_category']}" if "waste_category" in row and pd.notna(row["waste_category"]) else ""
        date_label = f" | {row['date']}" if "date" in row and pd.notna(row["date"]) else ""
        return (
            f"Prediction #{idx}{date_label}{cat_label} — "
            f"{row['predicted_food_waste_kg']:.2f} kg predicted ({row['meals_served']:.0f} meals)"
        )

    prediction_ids = available["prediction_id"].astype(int).tolist()

    # Selectbox outside form so default actual_waste updates dynamically when selection changes
    selected_id = st.selectbox(
        "Select saved prediction to reconcile",
        options=prediction_ids,
        index=len(prediction_ids) - 1,
        format_func=format_prediction
    )

    selected_row = available[available["prediction_id"] == selected_id].iloc[0]
    default_pred_val = round(float(selected_row["predicted_food_waste_kg"]), 2)

    with st.form("actual_waste_form"):
        st.info(
            f"**Selected Run:** Model predicted **{default_pred_val:.2f} kg** "
            f"for **{selected_row['meals_served']:.0f} meals**."
        )

        f_col1, f_col2 = st.columns([1, 2])
        with f_col1:
            actual_waste = st.number_input(
                "Actual Measured Food Waste (kg)",
                min_value=0.0,
                max_value=100000.0,
                value=default_pred_val,
                step=0.5,
                help="Enter the actual waste weight measured by the kitchen."
            )
        with f_col2:
            notes = st.text_input(
                "Measurement Notes (Optional)",
                placeholder="Example: Measured after dinner service closing; high rice leftovers."
            )

        submitted = st.form_submit_button(
            "💾 Save Actual Measurement",
            use_container_width=True
        )

    if submitted:
        existing_ids = set(
            pd.to_numeric(actual_df["prediction_id"], errors="coerce")
            .dropna()
            .astype(int)
        )

        if int(selected_id) in existing_ids:
            st.error("An actual measurement already exists for this prediction.")
        else:
            predicted_value = float(selected_row["predicted_food_waste_kg"])
            actual_value = float(actual_waste)
            absolute_error = abs(predicted_value - actual_value)

            new_record = pd.DataFrame([{
                "prediction_id": int(selected_id),
                "meals_served": float(selected_row["meals_served"]),
                "predicted_food_waste_kg": predicted_value,
                "actual_food_waste_kg": actual_value,
                "absolute_error_kg": absolute_error,
                "notes": notes.strip()
            }])

            if os.path.exists(ACTUAL_FILE) and os.path.getsize(ACTUAL_FILE) > 0:
                new_record.to_csv(ACTUAL_FILE, mode="a", header=False, index=False)
            else:
                new_record.to_csv(ACTUAL_FILE, index=False)

            st.cache_data.clear()
            st.success("Actual measurement saved successfully!")
            st.rerun()

# ==================================================
# RELOAD & CLEAN ACTUAL DATA
# ==================================================

actual_df = load_actual_df()

if actual_df.empty:
    st.divider()
    st.info(
        "No actual measurements recorded yet. "
        "Record a measurement above to begin evaluating live model accuracy."
    )
    st.stop()

for col in [
    "prediction_id",
    "meals_served",
    "predicted_food_waste_kg",
    "actual_food_waste_kg",
    "absolute_error_kg"
]:
    actual_df[col] = pd.to_numeric(actual_df[col], errors="coerce")

actual_df = actual_df.dropna(
    subset=[
        "predicted_food_waste_kg",
        "actual_food_waste_kg",
        "absolute_error_kg"
    ]
).reset_index(drop=True)

if actual_df.empty:
    st.warning("No valid actual measurement records found.")
    st.stop()

# Derived diagnostic columns
actual_df["signed_error_kg"] = (
    actual_df["predicted_food_waste_kg"] - actual_df["actual_food_waste_kg"]
)
actual_df["pct_error"] = np.where(
    actual_df["actual_food_waste_kg"] > 0,
    (actual_df["absolute_error_kg"] / actual_df["actual_food_waste_kg"]) * 100,
    np.nan
)

# ==================================================
# PERFORMANCE METRICS
# ==================================================

st.divider()
st.markdown("## 📊 Live Model Accuracy & Calibration")

mae = actual_df["absolute_error_kg"].mean()
rmse = np.sqrt((actual_df["signed_error_kg"] ** 2).mean())
mean_bias = actual_df["signed_error_kg"].mean()
total_predicted = actual_df["predicted_food_waste_kg"].sum()
total_actual = actual_df["actual_food_waste_kg"].sum()
cumulative_diff = total_predicted - total_actual

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Verified Runs",
    f"{len(actual_df):,}",
    f"{len(available)} pending"
)

c2.metric(
    "Total Actual Waste",
    f"{total_actual:.2f} kg",
    f"Pred: {total_predicted:.2f} kg"
)

c3.metric(
    "Live MAE",
    f"{mae:.2f} kg",
    "Avg error magnitude"
)

c4.metric(
    "Live RMSE",
    f"{rmse:.2f} kg",
    "Outlier-weighted error"
)

bias_label = "Over-predicting" if mean_bias > 0.05 else ("Under-predicting" if mean_bias < -0.05 else "Well calibrated")
c5.metric(
    "Mean Bias (Pred - Act)",
    f"{mean_bias:+.2f} kg",
    bias_label
)

# Calibration status banner
if abs(mean_bias) <= 0.5:
    st.success(
        f"**Well-Calibrated Predictions:** Average bias is within ±0.50 kg ({mean_bias:+.2f} kg), "
        f"indicating balanced forecasts across recorded shifts."
    )
elif mean_bias > 0.5:
    st.warning(
        f"**Slight Over-Prediction Tendency ({mean_bias:+.2f} kg avg):** The model predicts slightly more waste "
        f"than observed—helpful as a safety buffer, though prep quantities can be tightened slightly."
    )
else:
    st.warning(
        f"**Under-Prediction Tendency ({mean_bias:+.2f} kg avg):** Actual kitchen waste is running higher than "
        f"predicted ({cumulative_diff:+.2f} kg cumulative variance). Review portioning or untracked events."
    )

# ==================================================
# INTERACTIVE VISUALIZATIONS
# ==================================================

st.divider()
st.markdown("## 📈 Predicted vs Actual Visual Diagnostics")

chart_df = actual_df.copy()
chart_df["Measurement"] = [
    f"#{int(pid)} (Rec {i+1})" for i, pid in enumerate(chart_df["prediction_id"])
]

tab1, tab2, tab3 = st.tabs([
    "Grouped Comparison",
    "Ideal Parity Plot (Actual vs Predicted)",
    "Residual Bias & Error"
])

with tab1:
    chart_long = chart_df.melt(
        id_vars=["Measurement"],
        value_vars=["predicted_food_waste_kg", "actual_food_waste_kg"],
        var_name="Waste Type",
        value_name="Waste (kg)"
    )
    chart_long["Waste Type"] = chart_long["Waste Type"].map({
        "predicted_food_waste_kg": "Predicted Waste",
        "actual_food_waste_kg": "Actual Waste"
    })

    fig = px.bar(
        chart_long,
        x="Measurement",
        y="Waste (kg)",
        color="Waste Type",
        barmode="group",
        text_auto=".1f",
        color_discrete_map={
            "Predicted Waste": "#159B78",
            "Actual Waste": "#103B35"
        },
        title="Model Prediction vs Actual Kitchen Measurement"
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter", color="#526F5D"),
        height=410,
        margin=dict(l=20, r=20, t=55, b=30),
        xaxis=dict(showgrid=False, title=""),
        yaxis=dict(showgrid=True, gridcolor="#EDF2EE"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    max_val = max(
        chart_df["actual_food_waste_kg"].max(),
        chart_df["predicted_food_waste_kg"].max()
    ) * 1.15

    fig_scatter = px.scatter(
        chart_df,
        x="actual_food_waste_kg",
        y="predicted_food_waste_kg",
        size="meals_served",
        hover_name="Measurement",
        hover_data=["meals_served", "absolute_error_kg", "notes"],
        color_discrete_sequence=["#14795F"],
        title="Parity Check: How Close Are Predictions to the Ideal Diagonal?"
    )
    fig_scatter.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Ideal Fit (Predicted = Actual)",
            line=dict(color="#103B35", dash="dash", width=2)
        )
    )
    fig_scatter.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter", color="#526F5D"),
        height=410,
        margin=dict(l=20, r=20, t=55, b=30),
        xaxis=dict(title="Actual Measured Waste (kg)", showgrid=True, gridcolor="#EDF2EE", range=[0, max_val]),
        yaxis=dict(title="Predicted Waste (kg)", showgrid=True, gridcolor="#EDF2EE", range=[0, max_val]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.caption("Points above the dashed line represent over-predictions; points below represent under-predictions.")

with tab3:
    chart_df["Error Direction"] = np.where(
        chart_df["signed_error_kg"] >= 0,
        "Over-Predicted (+)",
        "Under-Predicted (-)"
    )
    fig_error = px.bar(
        chart_df,
        x="Measurement",
        y="signed_error_kg",
        color="Error Direction",
        text_auto="+.2f",
        color_discrete_map={
            "Over-Predicted (+)": "#159B78",
            "Under-Predicted (-)": "#D97706"
        },
        title="Signed Prediction Residual (Predicted minus Actual)"
    )
    fig_error.add_hline(y=0, line_color="#103B35", line_width=1.5)
    fig_error.update_traces(textposition="outside", cliponaxis=False)
    fig_error.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter", color="#526F5D"),
        height=390,
        xaxis=dict(showgrid=False, title=""),
        yaxis=dict(title="Signed Error (kg)", showgrid=True, gridcolor="#EDF2EE"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_error, use_container_width=True)

# ==================================================
# MEASUREMENT HISTORY & RECORD MANAGEMENT
# ==================================================

st.divider()
st.markdown("## 📋 Actual Measurement History")

display_df = actual_df[[
    "prediction_id",
    "meals_served",
    "predicted_food_waste_kg",
    "actual_food_waste_kg",
    "signed_error_kg",
    "absolute_error_kg",
    "notes"
]].copy()

display_df.columns = [
    "Prediction ID",
    "Meals Served",
    "Predicted (kg)",
    "Actual (kg)",
    "Bias (Pred - Act)",
    "Abs Error (kg)",
    "Notes"
]

st.dataframe(
    display_df.round(2),
    use_container_width=True,
    hide_index=True
)

dl_col, manage_col = st.columns([1, 2])

with dl_col:
    st.download_button(
        "📥 Download Actual Measurement Data",
        data=actual_df.to_csv(index=False).encode("utf-8"),
        file_name="WasteWise_Actual_Measurements.csv",
        mime="text/csv",
        use_container_width=True
    )

with manage_col:
    with st.expander("🗑️ Delete an Incorrectly Logged Measurement"):
        del_id = st.selectbox(
            "Select Prediction ID to remove from actual records",
            options=actual_df["prediction_id"].astype(int).tolist()
        )
        if st.button("Remove Selected Record"):
            updated_df = actual_df[actual_df["prediction_id"] != del_id][actual_columns]
            updated_df.to_csv(ACTUAL_FILE, index=False)
            st.cache_data.clear()
            st.success(f"Removed actual measurement for Prediction #{del_id}.")
            st.rerun()

st.caption(
    "MAE and RMSE above are calculated from live recorded kitchen measurements "
    "and are separate from the offline validation metrics."
)
st.caption(
    "WasteWise AI 2.0 | Actual vs Predicted Monitoring"
)