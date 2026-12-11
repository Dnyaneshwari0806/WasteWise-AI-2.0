
import streamlit as st
import pandas as pd
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="WasteWise AI",
    page_icon="🌱",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.main {
    background-color: #f7faf7;
}

.hero {
    background: linear-gradient(120deg, #064e3b, #059669);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero p {
    color: #e0f2e9;
    font-size: 17px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #bbf7d0;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🌱 WasteWise AI")
st.sidebar.caption("Smart Food Waste Management")
st.sidebar.divider()

# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">
    <h1>Welcome to WasteWise AI 🌱</h1>
    <p>
        Predict. Analyze. Reduce.<br>
        An AI-powered platform designed to minimize
        food waste and promote sustainable kitchens.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- LOAD HISTORY ----------------

history_file = "data/prediction_history.csv"

if os.path.exists(history_file):
    df = pd.read_csv(history_file)

    if not df.empty and {
        "meals_served",
        "predicted_food_waste_kg"
    }.issubset(df.columns):

        df["meals_served"] = pd.to_numeric(
            df["meals_served"], errors="coerce"
        )

        df["predicted_food_waste_kg"] = pd.to_numeric(
            df["predicted_food_waste_kg"], errors="coerce"
        )

        df = df.dropna(
            subset=["meals_served", "predicted_food_waste_kg"]
        )

    else:
        df = pd.DataFrame()

else:
    df = pd.DataFrame()

# ---------------- KPI SECTION ----------------

st.subheader("📊 Platform Overview")

if not df.empty:

    total_predictions = len(df)

    total_meals = df["meals_served"].sum()

    total_waste = df["predicted_food_waste_kg"].sum()

    average_waste = df["predicted_food_waste_kg"].mean()

else:
    total_predictions = 0
    total_meals = 0
    total_waste = 0
    average_waste = 0

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Predictions", f"{total_predictions:,}")

c2.metric("Meals Served", f"{total_meals:,.0f}")

c3.metric("Predicted Food Waste", f"{total_waste:.2f} kg")

c4.metric("Average Waste", f"{average_waste:.2f} kg")

st.divider()

# ---------------- ABOUT SECTION ----------------

st.subheader("🌍 Why WasteWise AI?")

st.write("""
Food waste is a major sustainability challenge.
WasteWise AI uses machine learning to estimate
food waste based on kitchen operations and
environmental conditions.

The platform helps kitchen managers make
data-driven decisions, improve meal planning
and reduce unnecessary food preparation.
""")

# ---------------- FEATURES ----------------

st.subheader("🚀 Platform Features")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🤖 AI Waste Prediction")
    st.write(
        "Estimate food waste using an ML model "
        "based on kitchen and environmental data."
    )

    st.markdown("### 📈 Analytics Dashboard")
    st.write(
        "Monitor prediction trends, waste categories "
        "and kitchen performance."
    )

with col2:
    st.markdown("### 📋 Prediction History")
    st.write(
        "Maintain and review historical food waste "
        "prediction records."
    )

    st.markdown("### 🌱 Sustainability")
    st.write(
        "Support better food planning and "
        "responsible resource utilization."
    )

st.divider()

# ---------------- RECENT PREDICTIONS ----------------

st.subheader("🕒 Recent Predictions")

if not df.empty:

    display_columns = [
        col for col in [
            "meals_served",
            "waste_category",
            "predicted_food_waste_kg"
        ]
        if col in df.columns
    ]

    st.dataframe(
        df[display_columns].tail(5).iloc[::-1],
        width="stretch",
        hide_index=True
    )

else:
    st.info("No prediction records available yet.")

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "WasteWise AI 2.0 | AI for Sustainability | "
    "Predict • Analyze • Reduce"
)
