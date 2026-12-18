import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Analytics | WasteWise AI",
    page_icon="📊",
    layout="wide"
)

# Uncomment once sidebar.py is created:
# from sidebar import render_sidebar
# render_sidebar()

HISTORY_FILE = "data/prediction_history.csv"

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

/* Metric Cards */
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
</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

st.title("📊 Kitchen Analytics")
st.caption("Explore food waste trends, operational drivers, and kitchen efficiency across logged predictions.")

# ==================================================
# LOAD & CLEAN DATA
# ==================================================

if not os.path.exists(HISTORY_FILE):
    st.warning("No prediction history found. Generate predictions first.")
    st.stop()

df = pd.read_csv(HISTORY_FILE)

if df.empty:
    st.warning("Prediction history is empty.")
    st.stop()

required = ["meals_served", "predicted_food_waste_kg"]
if not all(col in df.columns for col in required):
    st.error("Required prediction columns are missing.")
    st.stop()

df["meals_served"] = pd.to_numeric(df["meals_served"], errors="coerce")
df["predicted_food_waste_kg"] = pd.to_numeric(df["predicted_food_waste_kg"], errors="coerce")

df = df.dropna(subset=required).copy()
df = df[(df["meals_served"] > 0) & (df["predicted_food_waste_kg"] >= 0)].copy()

if df.empty:
    st.warning("No valid prediction records available.")
    st.stop()

df["waste_per_meal_g"] = (df["predicted_food_waste_kg"] / df["meals_served"]) * 1000

if "kitchen_staff" in df.columns:
    df["kitchen_staff"] = pd.to_numeric(df["kitchen_staff"], errors="coerce")
    df["meals_per_staff"] = np.where(
        df["kitchen_staff"] > 0,
        df["meals_served"] / df["kitchen_staff"],
        np.nan
    )

# Resolve operating_date reliably
if "operating_date" in df.columns:
    df["operating_date"] = pd.to_datetime(df["operating_date"], errors="coerce")
elif "date" in df.columns:
    df["operating_date"] = pd.to_datetime(df["date"], errors="coerce")
elif all(c in df.columns for c in ["year", "month", "day"]):
    df["operating_date"] = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")
else:
    df["operating_date"] = pd.NaT

# ==================================================
# ANALYTICS FILTERS (HORIZONTAL BAR)
# ==================================================

st.divider()
st.markdown("## 🔎 Analytics Filters")

filtered = df.copy()

f_col1, f_col2, f_col3, f_col4 = st.columns([2, 2, 2, 1.5])

with f_col1:
    if filtered["operating_date"].notna().any():
        valid_dates = filtered["operating_date"].dropna()
        min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
        if min_d < max_d:
            date_range = st.date_input(
                "Operating Date Range",
                value=(min_d, max_d),
                min_value=min_d,
                max_value=max_d
            )
            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                start_date, end_date = date_range
                filtered = filtered[
                    filtered["operating_date"].isna() |
                    filtered["operating_date"].dt.date.between(start_date, end_date)
                ]
        else:
            st.text_input("Operating Date", value=str(min_d), disabled=True)
    else:
        st.text_input("Operating Date", value="Unavailable", disabled=True)

with f_col2:
    if "waste_category" in filtered.columns:
        categories = sorted(filtered["waste_category"].dropna().astype(str).unique())
        selected_categories = st.multiselect(
            "Waste Category",
            options=categories,
            default=categories
        )
        filtered = filtered[filtered["waste_category"].astype(str).isin(selected_categories)]

with f_col3:
    if "staff_experience" in filtered.columns:
        exp_levels = sorted(filtered["staff_experience"].dropna().astype(str).unique())
        selected_exp = st.multiselect(
            "Staff Experience",
            options=exp_levels,
            default=exp_levels
        )
        filtered = filtered[filtered["staff_experience"].astype(str).isin(selected_exp)]

with f_col4:
    if "special_event" in filtered.columns:
        event_filter = st.selectbox(
            "Day Type",
            options=["All Days", "Regular Days", "Special Events"]
        )
        if event_filter == "Regular Days":
            filtered = filtered[pd.to_numeric(filtered["special_event"], errors="coerce") == 0]
        elif event_filter == "Special Events":
            filtered = filtered[pd.to_numeric(filtered["special_event"], errors="coerce") == 1]

if filtered.empty:
    st.warning("No records match the selected filters. Adjust filter selections above.")
    st.stop()

# ==================================================
# KPI CARDS
# ==================================================

st.divider()
st.markdown("## 📈 Performance Overview")

total_predictions = len(filtered)
total_meals = filtered["meals_served"].sum()
total_waste = filtered["predicted_food_waste_kg"].sum()
average_per_meal = (total_waste / total_meals * 1000) if total_meals > 0 else 0
peak_waste = filtered["predicted_food_waste_kg"].max()

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Filtered Runs", f"{total_predictions:,}", f"of {len(df):,} total")
c2.metric("Meals Represented", f"{total_meals:,.0f}", f"Avg {filtered['meals_served'].mean():.0f}/run")
c3.metric("Predicted Waste", f"{total_waste:,.2f} kg", f"Avg {filtered['predicted_food_waste_kg'].mean():.2f} kg/run")
c4.metric("Weighted Waste / Meal", f"{average_per_meal:.1f} g", "Target: < 100 g")
c5.metric("Peak Single-Run Waste", f"{peak_waste:.2f} kg", f"Max {filtered['waste_per_meal_g'].max():.0f} g/meal")

st.caption(
    "All values represent saved model predictions, not measured waste."
)

# ==================================================
# DAILY TREND WITH METRIC SELECTOR
# ==================================================

st.divider()
st.markdown("## 📉 Predicted Waste Trend")

trend_data = filtered.dropna(subset=["operating_date"]).copy()

if not trend_data.empty:
    t_ctrl1, t_ctrl2 = st.columns([1, 3])
    with t_ctrl1:
        trend_metric = st.radio(
            "Trend Metric",
            ["Total Predicted Waste (kg)", "Average Waste Per Meal (g)"],
            horizontal=False
        )
        show_rolling = st.checkbox("Overlay 3-Day Moving Average", value=True)

    with t_ctrl2:
        daily = (
            trend_data.groupby("operating_date", as_index=False)
            .agg(
                total_waste_kg=("predicted_food_waste_kg", "sum"),
                meals_served=("meals_served", "sum")
            )
            .sort_values("operating_date")
        )
        daily["avg_waste_per_meal_g"] = (daily["total_waste_kg"] / daily["meals_served"]) * 1000

        y_col = "total_waste_kg" if "Total" in trend_metric else "avg_waste_per_meal_g"
        y_label = "Predicted Waste (kg)" if "Total" in trend_metric else "Waste Per Meal (g)"

        fig = px.area(
            daily,
            x="operating_date",
            y=y_col,
            markers=True,
            color_discrete_sequence=["#159B78"],
            title=f"Daily {trend_metric}",
            hover_data=["meals_served", "total_waste_kg"]
        )

        fig.update_traces(
            line=dict(width=3),
            fillcolor="rgba(21,155,120,0.12)",
            name="Daily Value"
        )

        if show_rolling and len(daily) >= 3:
            daily["rolling_avg"] = daily[y_col].rolling(window=3, min_periods=1).mean()
            fig.add_trace(
                go.Scatter(
                    x=daily["operating_date"],
                    y=daily["rolling_avg"],
                    mode="lines",
                    name="3-Day Moving Avg",
                    line=dict(color="#103B35", width=2.5, dash="dash")
                )
            )

        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(family="Inter", color="#526F5D"),
            height=390,
            margin=dict(l=20, r=20, t=55, b=30),
            xaxis=dict(showgrid=False, title=""),
            yaxis=dict(title=y_label, showgrid=True, gridcolor="#EDF2EE"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )

        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Date information is unavailable for the trend chart.")

# ==================================================
# OPERATIONAL DRIVERS (TABBED DEEP DIVE)
# ==================================================

st.divider()
st.markdown("## ♻️ Operational & Category Breakdown")

tab_cat, tab_staff, tab_env = st.tabs([
    "Waste Category Analysis",
    "Staffing & Experience Impact",
    "Environmental & Event Factors"
])

green_palette = ["#103B35", "#14795F", "#159B78"]

with tab_cat:
    if "waste_category" in filtered.columns:
        category_data = (
            filtered.groupby("waste_category", as_index=False)
            .agg(
                total_waste_kg=("predicted_food_waste_kg", "sum"),
                avg_waste_per_meal_g=("waste_per_meal_g", "mean"),
                runs=("predicted_food_waste_kg", "count")
            )
            .sort_values("total_waste_kg", ascending=True)
        )

        cat_c1, cat_c2 = st.columns(2)

        with cat_c1:
            fig_category = px.bar(
                category_data,
                x="total_waste_kg",
                y="waste_category",
                orientation="h",
                text_auto=".2f",
                color="waste_category",
                color_discrete_sequence=green_palette,
                title="Cumulative Waste by Category (kg)",
                hover_data=["runs", "avg_waste_per_meal_g"]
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

        with cat_c2:
            fig_cat_eff = px.bar(
                category_data,
                x="waste_category",
                y="avg_waste_per_meal_g",
                text_auto=".1f",
                color="waste_category",
                color_discrete_sequence=green_palette,
                title="Average Intensity: Waste Per Meal (g)"
            )
            fig_cat_eff.update_traces(textposition="outside", cliponaxis=False)
            fig_cat_eff.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(family="Inter", color="#526F5D"),
                height=340,
                showlegend=False,
                margin=dict(l=20, r=20, t=55, b=30),
                xaxis=dict(title="", showgrid=False),
                yaxis=dict(title="Avg Waste / Meal (g)", showgrid=True, gridcolor="#EDF2EE")
            )
            st.plotly_chart(fig_cat_eff, use_container_width=True)
    else:
        st.info("Waste category column is unavailable.")

with tab_staff:
    s_c1, s_c2 = st.columns(2)

    with s_c1:
        if "staff_experience" in filtered.columns and filtered["staff_experience"].notna().any():
            exp_df = (
                filtered.groupby("staff_experience", as_index=False)
                .agg(
                    avg_waste_per_meal_g=("waste_per_meal_g", "mean"),
                    runs=("predicted_food_waste_kg", "count")
                )
            )
            fig_exp = px.bar(
                exp_df,
                x="staff_experience",
                y="avg_waste_per_meal_g",
                text_auto=".1f",
                color="staff_experience",
                color_discrete_sequence=green_palette,
                title="Avg Waste Per Meal by Staff Experience (g)",
                hover_data=["runs"]
            )
            fig_exp.update_traces(textposition="outside", cliponaxis=False)
            fig_exp.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(family="Inter", color="#526F5D"),
                height=340,
                showlegend=False,
                xaxis=dict(title="", showgrid=False),
                yaxis=dict(title="Avg Waste / Meal (g)", showgrid=True, gridcolor="#EDF2EE")
            )
            st.plotly_chart(fig_exp, use_container_width=True)
        else:
            st.info("Staff experience data is unavailable.")

    with s_c2:
        if "meals_per_staff" in filtered.columns and filtered["meals_per_staff"].notna().any():
            fig_workload = px.scatter(
                filtered.dropna(subset=["meals_per_staff"]),
                x="meals_per_staff",
                y="waste_per_meal_g",
                color="waste_category" if "waste_category" in filtered.columns else None,
                color_discrete_sequence=green_palette,
                title="Staff Workload (Meals/Staff) vs Waste Intensity (g/Meal)",
                hover_data=["meals_served", "kitchen_staff"]
            )
            fig_workload.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(family="Inter", color="#526F5D"),
                height=340,
                xaxis=dict(title="Meals Served per Staff Member", showgrid=True, gridcolor="#EDF2EE"),
                yaxis=dict(title="Waste Per Meal (g)", showgrid=True, gridcolor="#EDF2EE")
            )
            st.plotly_chart(fig_workload, use_container_width=True)
        else:
            st.info("Kitchen staff count data is unavailable.")

with tab_env:
    e_c1, e_c2 = st.columns(2)

    with e_c1:
        if "temperature_C" in filtered.columns and pd.to_numeric(filtered["temperature_C"], errors="coerce").notna().any():
            temp_df = filtered.copy()
            temp_df["temperature_C"] = pd.to_numeric(temp_df["temperature_C"], errors="coerce")
            fig_temp = px.scatter(
                temp_df.dropna(subset=["temperature_C"]),
                x="temperature_C",
                y="predicted_food_waste_kg",
                color="waste_category" if "waste_category" in temp_df.columns else None,
                color_discrete_sequence=green_palette,
                title="Ambient Temperature (°C) vs Predicted Waste (kg)",
                hover_data=["meals_served", "waste_per_meal_g"]
            )
            fig_temp.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(family="Inter", color="#526F5D"),
                height=340,
                xaxis=dict(title="Temperature (°C)", showgrid=True, gridcolor="#EDF2EE"),
                yaxis=dict(title="Predicted Waste (kg)", showgrid=True, gridcolor="#EDF2EE")
            )
            st.plotly_chart(fig_temp, use_container_width=True)
        else:
            st.info("Temperature data is unavailable.")

    with e_c2:
        if "special_event" in filtered.columns and pd.to_numeric(filtered["special_event"], errors="coerce").notna().any():
            ev_df = filtered.copy()
            ev_df["Day Type"] = np.where(
                pd.to_numeric(ev_df["special_event"], errors="coerce") == 1,
                "Special Event / Festival",
                "Regular Service Day"
            )
            ev_summary = (
                ev_df.groupby("Day Type", as_index=False)
                .agg(
                    avg_waste_kg=("predicted_food_waste_kg", "mean"),
                    avg_waste_per_meal_g=("waste_per_meal_g", "mean"),
                    runs=("predicted_food_waste_kg", "count")
                )
            )
            fig_ev = px.bar(
                ev_summary,
                x="Day Type",
                y="avg_waste_per_meal_g",
                text_auto=".1f",
                color="Day Type",
                color_discrete_sequence=["#14795F", "#103B35"],
                title="Regular Days vs Special Events (Avg g/Meal)",
                hover_data=["avg_waste_kg", "runs"]
            )
            fig_ev.update_traces(textposition="outside", cliponaxis=False)
            fig_ev.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(family="Inter", color="#526F5D"),
                height=340,
                showlegend=False,
                xaxis=dict(title="", showgrid=False),
                yaxis=dict(title="Avg Waste / Meal (g)", showgrid=True, gridcolor="#EDF2EE")
            )
            st.plotly_chart(fig_ev, use_container_width=True)
        else:
            st.info("Special event data is unavailable.")

# ==================================================
# MEALS VS WASTE SCATTER
# ==================================================

st.divider()
st.markdown("## 🍽️ Meals Served vs Predicted Waste")

fig_scatter = px.scatter(
    filtered,
    x="meals_served",
    y="predicted_food_waste_kg",
    size="waste_per_meal_g",
    color="waste_category" if "waste_category" in filtered.columns else None,
    hover_data=["waste_per_meal_g"],
    title="Volume Scaling: Meals Served vs Predicted Waste (Bubble Size = Waste/Meal)",
    color_discrete_sequence=green_palette
)

fig_scatter.update_layout(
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(family="Inter", color="#526F5D"),
    height=380,
    xaxis=dict(title="Meals Served", showgrid=True, gridcolor="#EDF2EE"),
    yaxis=dict(title="Predicted Waste (kg)", showgrid=True, gridcolor="#EDF2EE")
)

st.plotly_chart(fig_scatter, use_container_width=True)

# ==================================================
# PREDICTION HISTORY TABLE & EXPORT
# ==================================================

st.divider()
st.markdown("## 📋 Prediction History")

search = st.text_input(
    "Search prediction history",
    placeholder="Search by category, experience, date, or value..."
)

display_df = filtered.copy()

if "operating_date" in display_df.columns and display_df["operating_date"].notna().any():
    display_df["operating_date"] = display_df["operating_date"].dt.strftime("%Y-%m-%d")

if search:
    mask = display_df.astype(str).apply(
        lambda col: col.str.contains(search, case=False, na=False)
    ).any(axis=1)
    display_df = display_df[mask]

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "📥 Download Filtered Analytics (CSV)",
    data=display_df.to_csv(index=False).encode("utf-8"),
    file_name="WasteWise_Analytics.csv",
    mime="text/csv"
)

st.caption(
    "WasteWise AI 2.0 | Kitchen Analytics Dashboard"
)