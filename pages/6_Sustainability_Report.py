import streamlit as st
import pandas as pd
import plotly.express as px
import os
from datetime import datetime
from io import BytesIO

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Sustainability Report | WasteWise AI",
    page_icon="🌱",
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

p {
    color: #526F5D;
}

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

.metric-card {
    background: white;
    padding: 21px;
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
    font-size: 26px;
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
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E5EEE8;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    height: 100%;
}

.stDownloadButton button {
    background-color: #14795F;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
}

.stDownloadButton button:hover {
    background-color: #103B35;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

st.title("🌱 Sustainability Impact Report")
st.caption(
    "A data-driven overview of kitchen food waste predictions, environmental footprint indicators, and monitoring activity."
)

# ==================================================
# LOAD & CLEAN PREDICTION DATA
# ==================================================

if not os.path.exists(HISTORY_FILE):
    st.warning("No prediction history found. Make predictions first.")
    st.stop()

predictions = pd.read_csv(HISTORY_FILE)

if predictions.empty:
    st.warning("Prediction history is empty.")
    st.stop()

required_columns = ["predicted_food_waste_kg", "meals_served"]
missing_columns = [col for col in required_columns if col not in predictions.columns]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()

predictions["predicted_food_waste_kg"] = pd.to_numeric(
    predictions["predicted_food_waste_kg"], errors="coerce"
)
predictions["meals_served"] = pd.to_numeric(
    predictions["meals_served"], errors="coerce"
)

predictions = predictions.dropna(subset=["predicted_food_waste_kg", "meals_served"])
predictions = predictions[
    (predictions["predicted_food_waste_kg"] >= 0) &
    (predictions["meals_served"] > 0)
].copy()

if predictions.empty:
    st.warning("No valid prediction records are available.")
    st.stop()

# Resolve or reconstruct operating date column
date_column = None
for col in ["operating_date", "date"]:
    if col in predictions.columns:
        predictions[col] = pd.to_datetime(predictions[col], errors="coerce")
        if predictions[col].notna().any():
            date_column = col
            break

if date_column is None and {"year", "month", "day"}.issubset(predictions.columns):
    predictions["reconstructed_date"] = pd.to_datetime(
        predictions[["year", "month", "day"]], errors="coerce"
    )
    if predictions["reconstructed_date"].notna().any():
        date_column = "reconstructed_date"

# ==================================================
# REPORT SCOPE FILTERS
# ==================================================

st.divider()
with st.expander("🔎 Filter Report Scope (Optional)", expanded=False):
    f_col1, f_col2 = st.columns(2)

    filtered_predictions = predictions.copy()

    with f_col1:
        if "waste_category" in filtered_predictions.columns:
            all_cats = sorted(filtered_predictions["waste_category"].dropna().unique().tolist())
            selected_cats = st.multiselect(
                "Filter by Waste Category",
                options=all_cats,
                default=all_cats
            )
            if selected_cats:
                filtered_predictions = filtered_predictions[
                    filtered_predictions["waste_category"].isin(selected_cats)
                ]
        else:
            st.info("Category filtering unavailable (no category column).")

    with f_col2:
        if date_column and filtered_predictions[date_column].notna().any():
            min_d = filtered_predictions[date_column].min().date()
            max_d = filtered_predictions[date_column].max().date()
            if min_d < max_d:
                date_range = st.date_input(
                    "Filter by Operating Date Range",
                    value=(min_d, max_d),
                    min_value=min_d,
                    max_value=max_d
                )
                if isinstance(date_range, tuple) and len(date_range) == 2:
                    start_d, end_d = date_range
                    filtered_predictions = filtered_predictions[
                        (filtered_predictions[date_column].dt.date >= start_d) &
                        (filtered_predictions[date_column].dt.date <= end_d)
                    ]
            else:
                st.info(f"All records belong to a single date: {min_d}")
        else:
            st.info("Date range filtering unavailable.")

if filtered_predictions.empty:
    st.warning("No records match your selected filters. Adjust filter criteria above.")
    st.stop()

filtered_predictions["waste_per_meal_g"] = (
    filtered_predictions["predicted_food_waste_kg"] /
    filtered_predictions["meals_served"] * 1000
)

predicted_total = filtered_predictions["predicted_food_waste_kg"].sum()
meals_total = filtered_predictions["meals_served"].sum()
average_per_meal = (predicted_total / meals_total * 1000) if meals_total > 0 else 0

# Derived sustainability proxy indicators
est_co2_kg = predicted_total * 2.5       # ~2.5 kg CO2e per kg food waste
est_water_kl = predicted_total * 1.0     # ~1,000 L (1 kL) water footprint per kg food
est_cost_inr = predicted_total * 120.0   # ~₹120/kg average prepared meal ingredient value

# ==================================================
# LOAD ACTUAL WASTE DATA
# ==================================================

actual_df = pd.DataFrame()
actual_total = None
average_error = None

if os.path.exists(ACTUAL_FILE) and os.path.getsize(ACTUAL_FILE) > 0:
    actual_df = pd.read_csv(ACTUAL_FILE)
    if not actual_df.empty and "actual_food_waste_kg" in actual_df.columns:
        actual_df["actual_food_waste_kg"] = pd.to_numeric(
            actual_df["actual_food_waste_kg"], errors="coerce"
        )
        if actual_df["actual_food_waste_kg"].notna().any():
            actual_total = actual_df["actual_food_waste_kg"].sum()

    if not actual_df.empty and "absolute_error_kg" in actual_df.columns:
        actual_df["absolute_error_kg"] = pd.to_numeric(
            actual_df["absolute_error_kg"], errors="coerce"
        )
        if actual_df["absolute_error_kg"].notna().any():
            average_error = actual_df["absolute_error_kg"].mean()

# ==================================================
# PROJECT SUMMARY KPI CARDS
# ==================================================

st.markdown("## 📊 Project Summary")

col1, col2, col3, col4 = st.columns(4)

metrics = [
    ("Total Predictions", f"{len(filtered_predictions):,}", "Logged operational runs"),
    ("Meals Represented", f"{meals_total:,.0f}", "Cumulative dining volume"),
    ("Predicted Waste", f"{predicted_total:,.2f} kg", "Model-estimated total"),
    ("Avg Waste Per Meal", f"{average_per_meal:,.1f} g", "Weighted across all meals")
]

for col, (label, value, sub) in zip([col1, col2, col3, col4], metrics):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("")
st.markdown("### 🌍 Estimated Resource & Environmental Footprint")
st.caption("Proxy impact indicators derived from cumulative predicted food waste volume.")

e_col1, e_col2, e_col3 = st.columns(3)

env_metrics = [
    ("Est. Carbon Footprint", f"{est_co2_kg:,.1f} kg CO₂e", "Factor: ~2.5 kg CO₂e / kg waste"),
    ("Est. Embedded Water", f"{est_water_kl:,.1f} kL", "Factor: ~1,000 L / kg food"),
    ("Est. Food Value at Risk", f"₹{est_cost_inr:,.0f}", "Baseline: ₹120 / kg prepared food")
]

for col, (label, value, sub) in zip([e_col1, e_col2, e_col3], env_metrics):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """, unsafe_allow_html=True)

if actual_total is not None:
    st.markdown("")
    st.markdown("### ✅ Verified Actual Waste Monitoring")
    actual_col1, actual_col2, actual_col3 = st.columns(3)
    actual_col1.metric("Recorded Actual Waste", f"{actual_total:,.2f} kg", f"{len(actual_df)} verified runs")
    if average_error is not None:
        actual_col2.metric("Average Absolute Error", f"{average_error:.2f} kg", "Live prediction accuracy")
    coverage_pct = min(100.0, (len(actual_df) / len(predictions)) * 100)
    actual_col3.metric("Audit Verification Rate", f"{coverage_pct:.1f}%", "Predictions reconciled with actuals")

# ==================================================
# MONTHLY & DAY-OF-WEEK TRENDS
# ==================================================

st.divider()
st.markdown("## 📈 Temporal Waste Trends")

if date_column and filtered_predictions[date_column].notna().any():
    dated_df = filtered_predictions.dropna(subset=[date_column]).copy()
    dated_df["Month"] = dated_df[date_column].dt.to_period("M").astype(str)
    dated_df["DayOfWeek"] = dated_df[date_column].dt.day_name()

    t_col1, t_col2 = st.columns([3, 2])

    with t_col1:
        monthly_summary = (
            dated_df.groupby("Month", as_index=False)
            .agg(
                predicted_food_waste_kg=("predicted_food_waste_kg", "sum"),
                meals_served=("meals_served", "sum")
            )
        )

        fig_trend = px.area(
            monthly_summary,
            x="Month",
            y="predicted_food_waste_kg",
            markers=True,
            title="Monthly Predicted Food Waste (kg)",
            color_discrete_sequence=["#159B78"],
            hover_data=["meals_served"]
        )
        fig_trend.update_traces(
            line=dict(width=3),
            fillcolor="rgba(21,155,120,0.12)"
        )
        fig_trend.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(family="Inter", color="#526F5D"),
            height=380,
            margin=dict(l=20, r=20, t=55, b=30),
            xaxis=dict(showgrid=False, title=""),
            yaxis=dict(title="Predicted Waste (kg)", showgrid=True, gridcolor="#EDF2EE")
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with t_col2:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow_summary = (
            dated_df.groupby("DayOfWeek", as_index=False)["waste_per_meal_g"]
            .mean()
        )
        dow_summary["DayOfWeek"] = pd.Categorical(
            dow_summary["DayOfWeek"], categories=day_order, ordered=True
        )
        dow_summary = dow_summary.sort_values("DayOfWeek")

        fig_dow = px.bar(
            dow_summary,
            x="DayOfWeek",
            y="waste_per_meal_g",
            text_auto=".1f",
            title="Avg Waste per Meal by Day (g)",
            color_discrete_sequence=["#103B35"]
        )
        fig_dow.update_traces(textposition="outside", cliponaxis=False)
        fig_dow.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(family="Inter", color="#526F5D"),
            height=380,
            margin=dict(l=20, r=20, t=55, b=30),
            xaxis=dict(showgrid=False, title=""),
            yaxis=dict(title="Avg Waste / Meal (g)", showgrid=True, gridcolor="#EDF2EE")
        )
        st.plotly_chart(fig_dow, use_container_width=True)
else:
    st.info("No valid dates available for monthly or day-of-week trend analysis.")

# ==================================================
# CATEGORY BREAKDOWN
# ==================================================

st.divider()
st.markdown("## ♻️ Waste Category Analysis")

if "waste_category" in filtered_predictions.columns:
    category_data = (
        filtered_predictions.groupby("waste_category", as_index=False)
        .agg(
            predicted_food_waste_kg=("predicted_food_waste_kg", "sum"),
            meals_served=("meals_served", "sum"),
            avg_waste_per_meal_g=("waste_per_meal_g", "mean"),
            run_count=("predicted_food_waste_kg", "count")
        )
        .sort_values("predicted_food_waste_kg", ascending=True)
    )

    cat_col1, cat_col2 = st.columns([3, 2])

    with cat_col1:
        fig_category = px.bar(
            category_data,
            x="predicted_food_waste_kg",
            y="waste_category",
            orientation="h",
            text_auto=".2f",
            color="waste_category",
            color_discrete_sequence=["#103B35", "#14795F", "#159B78"],
            title="Cumulative Predicted Waste by Category (kg)",
            hover_data=["run_count", "avg_waste_per_meal_g"]
        )
        fig_category.update_traces(textposition="outside", cliponaxis=False)
        fig_category.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(family="Inter", color="#526F5D"),
            height=340,
            showlegend=False,
            margin=dict(l=20, r=40, t=55, b=30),
            xaxis=dict(title="Predicted Waste (kg)", showgrid=True, gridcolor="#EDF2EE"),
            yaxis=dict(title="", showgrid=False)
        )
        st.plotly_chart(fig_category, use_container_width=True)

    with cat_col2:
        fig_pie = px.pie(
            category_data,
            values="predicted_food_waste_kg",
            names="waste_category",
            hole=0.52,
            title="Share of Total Predicted Waste",
            color_discrete_sequence=["#103B35", "#14795F", "#159B78"]
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(
            paper_bgcolor="white",
            font=dict(family="Inter", color="#526F5D"),
            height=340,
            showlegend=False,
            margin=dict(l=20, r=20, t=55, b=30)
        )
        st.plotly_chart(fig_pie, use_container_width=True)
else:
    category_data = pd.DataFrame()
    st.info("Waste category information is unavailable.")

# ==================================================
# SUSTAINABILITY INSIGHTS
# ==================================================

st.divider()
st.markdown("## 💡 Key Sustainability Takeaways")

highest_category = "N/A"
highest_cat_kg = 0.0
if "waste_category" in filtered_predictions.columns and not category_data.empty:
    top_cat_row = category_data.sort_values("predicted_food_waste_kg", ascending=False).iloc[0]
    highest_category = top_cat_row["waste_category"]
    highest_cat_kg = top_cat_row["predicted_food_waste_kg"]

ins_col1, ins_col2 = st.columns(2)

with ins_col1:
    st.markdown(f"""
    <div class="section-card">
        <h4 style="color:#173B2D; margin-top:0;">📊 Operational Volume & Efficiency</h4>
        <ul style="color:#526F5D; font-size:14px; line-height:1.6; margin-bottom:0;">
            <li>Analyzed <b>{len(filtered_predictions):,} prediction runs</b> covering <b>{meals_total:,.0f} meals</b>.</li>
            <li>Weighted average predicted waste is <b>{average_per_meal:.2f} g per meal</b> across selected records.</li>
            <li>Highest cumulative waste driver is <b>{highest_category}</b> (<b>{highest_cat_kg:.2f} kg</b> total).</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with ins_col2:
    actual_summary_item = (
        f"<li>Recorded actual kitchen waste totals <b>{actual_total:,.2f} kg</b> "
        f"(Avg error: <b>{average_error:.2f} kg</b>).</li>"
        if actual_total is not None and average_error is not None
        else (
            f"<li>Recorded actual kitchen waste totals <b>{actual_total:,.2f} kg</b>.</li>"
            if actual_total is not None
            else "<li>No actual kitchen measurements logged yet—use <b>Actual vs Predicted</b> to reconcile runs.</li>"
        )
    )
    st.markdown(f"""
    <div class="section-card">
        <h4 style="color:#173B2D; margin-top:0;">🌱 Impact & Verification Status</h4>
        <ul style="color:#526F5D; font-size:14px; line-height:1.6; margin-bottom:0;">
            <li>Cumulative predicted waste corresponds to ~<b>{est_co2_kg:,.1f} kg CO₂e</b> and <b>₹{est_cost_inr:,.0f}</b> in food value.</li>
            {actual_summary_item}
            <li>Targeting a <b>20% reduction</b> in <b>{highest_category}</b> could save ~<b>{highest_cat_kg * 0.20:.2f} kg</b> of food.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.markdown("")
st.caption(
    "Disclaimer: Predicted waste and environmental impact figures represent model-derived estimates, "
    "not independently audited reductions or verified carbon offsets."
)

# ==================================================
# EXCEL EXPORT
# ==================================================

st.divider()
st.markdown("## 📥 Download Sustainability Report")

output = BytesIO()

summary = pd.DataFrame({
    "Metric": [
        "Report Generated On",
        "Total Predictions (Filtered)",
        "Total Meals Represented",
        "Total Predicted Waste (kg)",
        "Average Predicted Waste Per Meal (g)",
        "Estimated Carbon Footprint (kg CO2e)",
        "Estimated Food Value at Risk (INR)",
        "Total Recorded Actual Waste (kg)",
        "Average Absolute Prediction Error (kg)"
    ],
    "Value": [
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        len(filtered_predictions),
        meals_total,
        round(predicted_total, 2),
        round(average_per_meal, 2),
        round(est_co2_kg, 2),
        round(est_cost_inr, 2),
        round(actual_total, 2) if actual_total is not None else "Not recorded",
        round(average_error, 2) if average_error is not None else "Not available"
    ]
})

with pd.ExcelWriter(output, engine="openpyxl") as writer:
    summary.to_excel(writer, sheet_name="Executive Summary", index=False)

    if not category_data.empty:
        category_data.to_excel(writer, sheet_name="Category Breakdown", index=False)

    filtered_predictions.to_excel(writer, sheet_name="Predictions", index=False)

    if not actual_df.empty:
        actual_df.to_excel(writer, sheet_name="Actual Measurements", index=False)

st.download_button(
    label="📥 Download Multi-Sheet Sustainability Report (Excel)",
    data=output.getvalue(),
    file_name=f"WasteWise_Sustainability_Report_{datetime.now():%Y%m%d}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

st.caption("WasteWise AI 2.0 | Sustainability Monitoring Dashboard")