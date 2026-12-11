
import streamlit as st
import pandas as pd
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="WasteWise AI | Recommendations",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Smart Sustainability Recommendations")
st.caption("Data-driven suggestions for reducing kitchen food waste")

# ---------------- LOAD DATA ----------------

history_file = "data/prediction_history.csv"

if not os.path.exists(history_file):
    st.warning("No prediction history found. Generate a prediction first.")
    st.stop()

df = pd.read_csv(history_file)

if df.empty:
    st.warning("No prediction records available.")
    st.stop()

# ---------------- VALIDATE DATA ----------------

required = [
    "meals_served",
    "predicted_food_waste_kg"
]

missing = set(required) - set(df.columns)

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

for col in [
    "meals_served",
    "predicted_food_waste_kg",
    "temperature_C",
    "humidity_percent"
]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(
    subset=["meals_served", "predicted_food_waste_kg"]
)

df = df[df["meals_served"] > 0]

if df.empty:
    st.warning("No valid prediction records available.")
    st.stop()

# ---------------- LATEST PREDICTION ----------------

latest = df.iloc[-1]

meals = latest["meals_served"]
waste = latest["predicted_food_waste_kg"]

waste_per_meal = (waste / meals) * 1000

st.subheader("📊 Latest Kitchen Prediction")

c1, c2, c3 = st.columns(3)

c1.metric("Meals Served", f"{meals:,.0f}")
c2.metric("Predicted Waste", f"{waste:.2f} kg")
c3.metric("Waste Per Meal", f"{waste_per_meal:.1f} g")

st.divider()

# ---------------- WASTE STATUS ----------------

st.subheader("🔍 Waste Assessment")

if waste_per_meal >= 150:
    st.error("High predicted waste per meal")
    st.write(
        "Review meal preparation quantities and serving requirements."
    )

elif waste_per_meal >= 100:
    st.warning("Moderate predicted waste per meal")
    st.write(
        "Monitor leftover quantities and improve meal planning."
    )

else:
    st.success("Relatively low predicted waste per meal")
    st.write(
        "Continue monitoring kitchen operations and maintain current practices."
    )

# ---------------- RECOMMENDATIONS ----------------

st.divider()
st.subheader("💡 Recommended Actions")

recommendations = []

# Waste level recommendations

if waste_per_meal >= 150:
    recommendations.append((
        "🍽️ Optimize meal preparation",
        "Review attendance patterns and prepare smaller batches where practical."
    ))

    recommendations.append((
        "📦 Improve portion management",
        "Monitor serving sizes and offer appropriate portion options."
    ))

elif waste_per_meal >= 100:
    recommendations.append((
        "📋 Monitor daily leftovers",
        "Record leftover quantities and identify meals with recurring waste."
    ))

else:
    recommendations.append((
        "✅ Maintain efficient preparation",
        "Continue tracking demand and avoid unnecessary overproduction."
    ))

# Temperature recommendations

if (
    "temperature_C" in df.columns
    and pd.notna(latest.get("temperature_C"))
    and latest["temperature_C"] >= 30
):
    recommendations.append((
        "🌡️ Monitor food storage",
        "Check refrigeration, storage temperatures and food safety procedures."
    ))

# Humidity recommendations

if (
    "humidity_percent" in df.columns
    and pd.notna(latest.get("humidity_percent"))
    and latest["humidity_percent"] >= 70
):
    recommendations.append((
        "💧 Check storage conditions",
        "Monitor moisture levels and use appropriate dry, ventilated storage."
    ))

# Category recommendations

if "waste_category" in df.columns:
    category = latest.get("waste_category")

    if pd.notna(category):
        recommendations.append((
            "🗂️ Review waste category",
            f"Track preparation and leftover quantities for {category}."
        ))

# Special event recommendations

if "special_event" in df.columns:
    event = latest.get("special_event")

    if pd.notna(event) and str(event).lower() in [
        "1", "true", "yes"
    ]:
        recommendations.append((
            "🎉 Plan for special events",
            "Use event attendance estimates to adjust food preparation."
        ))

# Display recommendations

for title, description in recommendations:

    with st.container(border=True):
        st.markdown(f"### {title}")
        st.write(description)

# ---------------- HISTORICAL COMPARISON ----------------

st.divider()
st.subheader("📈 Historical Waste Comparison")

average = df["predicted_food_waste_kg"].mean()

st.metric(
    "Average Predicted Waste",
    f"{average:.2f} kg"
)

if waste > average:
    st.warning(
        f"The latest prediction is {waste - average:.2f} kg "
        "above the historical average."
    )
elif waste < average:
    st.success(
        f"The latest prediction is {average - waste:.2f} kg "
        "below the historical average."
    )
else:
    st.info("The latest prediction equals the historical average.")

st.caption(
    "Recommendations are rule-based suggestions using prediction "
    "and kitchen inputs. They are not independently validated "
    "measurements of actual food waste."
)

st.divider()
st.caption("WasteWise AI 2.0 | Sustainable Kitchen Management")