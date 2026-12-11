
import streamlit as st
import pandas as pd
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="WasteWise AI | Analytics",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 WasteWise AI Dashboard")
st.caption("AI-powered Food Waste Analytics & Monitoring")

# ---------------- LOAD DATA ----------------

history_file = "data/prediction_history.csv"

if not os.path.exists(history_file):
    st.warning("No prediction history found. Generate a prediction first.")
    st.stop()

df = pd.read_csv(history_file)

if df.empty:
    st.warning("Prediction history is empty.")
    st.stop()

required_columns = [
    "meals_served",
    "predicted_food_waste_kg",
    "year",
    "month",
    "day"
]

missing = set(required_columns) - set(df.columns)

if missing:
    st.error(f"Missing columns in history: {missing}")
    st.stop()

# ---------------- DATA PROCESSING ----------------

df["date"] = pd.to_datetime(
    df[["year", "month", "day"]],
    errors="coerce"
)

df["predicted_food_waste_kg"] = pd.to_numeric(
    df["predicted_food_waste_kg"],
    errors="coerce"
)

df["meals_served"] = pd.to_numeric(
    df["meals_served"],
    errors="coerce"
)

df = df.dropna(
    subset=["date", "predicted_food_waste_kg", "meals_served"]
)

if df.empty:
    st.warning("No valid prediction records available.")
    st.stop()

# ---------------- KPI METRICS ----------------

total_predictions = len(df)

total_meals = df["meals_served"].sum()

total_waste = df["predicted_food_waste_kg"].sum()

average_waste = df["predicted_food_waste_kg"].mean()

highest_waste = df["predicted_food_waste_kg"].max()

st.subheader("📊 Key Performance Indicators")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Predictions", total_predictions)

c2.metric("Total Meals Served", f"{total_meals:,.0f}")

c3.metric("Total Predicted Waste", f"{total_waste:,.2f} kg")

c4.metric("Average Waste", f"{average_waste:.2f} kg")

st.divider()

# ---------------- WASTE TREND ----------------

st.subheader("📈 Food Waste Trend")

daily_waste = (
    df.groupby("date")["predicted_food_waste_kg"]
    .sum()
    .sort_index()
)

st.line_chart(
    daily_waste,
    x_label="Date",
    y_label="Predicted Waste (kg)"
)

# ---------------- MEALS VS WASTE ----------------

st.subheader("🍽️ Meals Served vs Predicted Waste")

comparison = df[
    ["meals_served", "predicted_food_waste_kg"]
].copy()

st.bar_chart(comparison)

# ---------------- CATEGORY ANALYSIS ----------------

if "waste_category" in df.columns:

    st.subheader("🗂️ Waste Category Analysis")

    category_data = (
        df.groupby("waste_category")["predicted_food_waste_kg"]
        .sum()
        .sort_values(ascending=False)
    )

    st.bar_chart(category_data)

# ---------------- PREDICTION HISTORY ----------------

st.divider()

st.subheader("📋 Prediction History")

st.dataframe(
    df.sort_values("date", ascending=False),
    width="stretch",
    hide_index=True
)

# ---------------- DOWNLOAD REPORT ----------------

st.download_button(
    label="⬇️ Download Prediction Report",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="wastewise_prediction_report.csv",
    mime="text/csv"
)

st.caption("WasteWise AI 2.0 | Food Waste Analytics Platform")
