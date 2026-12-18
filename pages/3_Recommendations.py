import streamlit as st
import pandas as pd
import os
from datetime import datetime

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Recommendations | WasteWise AI",
    page_icon="💡",
    layout="wide"
)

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

/* Cards */
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border: 1px solid #E1EBE3;
    border-radius: 14px;
    box-shadow: 0 2px 6px rgba(23, 59, 45, 0.03);
}

.recommendation-card {
    background: white;
    border: 1px solid #E1EBE3;
    border-left: 5px solid #103B35;
    padding: 22px;
    border-radius: 14px;
    margin-bottom: 15px;
    box-shadow: 0 2px 6px rgba(23, 59, 45, 0.03);
}

.badge-high {
    background-color: #FDE8E8;
    color: #9B1C1C;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 13px;
}

.badge-moderate {
    background-color: #FEF3C7;
    color: #92400E;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 13px;
}

.badge-low {
    background-color: #DEF7EC;
    color: #03543F;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

st.title("💡 Smart Recommendations")
st.caption(
    "Data-driven operational suggestions and impact targets for reducing kitchen food waste."
)

# ==================================================
# LOAD & VALIDATE HISTORY
# ==================================================

if not os.path.exists(HISTORY_FILE):
    st.warning("No prediction history found. Generate a prediction first.")
    st.stop()

df = pd.read_csv(HISTORY_FILE)

if df.empty:
    st.warning("Prediction history is empty.")
    st.stop()

required = [
    "meals_served",
    "predicted_food_waste_kg",
    "waste_category"
]

missing = [col for col in required if col not in df.columns]
if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

df["predicted_food_waste_kg"] = pd.to_numeric(df["predicted_food_waste_kg"], errors="coerce")
df["meals_served"] = pd.to_numeric(df["meals_served"], errors="coerce")

df = df.dropna(subset=["predicted_food_waste_kg", "meals_served"])
df = df[(df["meals_served"] > 0) & (df["predicted_food_waste_kg"] >= 0)].reset_index(drop=True)

if df.empty:
    st.warning("No valid prediction records found.")
    st.stop()

# ==================================================
# RECORD SELECTOR (LATEST OR PAST RUN)
# ==================================================

record_options = []
for idx, row in df.iterrows():
    label_prefix = "Latest" if idx == len(df) - 1 else f"Record #{idx + 1}"
    date_str = f" | {row['date']}" if "date" in df.columns and pd.notna(row["date"]) else ""
    record_options.append(
        f"{label_prefix}{date_str} — {row['waste_category']} ({row['predicted_food_waste_kg']:.2f} kg)"
    )

selected_label = st.selectbox(
    "Select Prediction Record to Analyze",
    options=record_options,
    index=len(record_options) - 1
)
selected_idx = record_options.index(selected_label)
selected_row = df.iloc[selected_idx]

# ==================================================
# EXTRACT METRICS
# ==================================================

prediction = float(selected_row["predicted_food_waste_kg"])
meals = float(selected_row["meals_served"])
category = str(selected_row["waste_category"]).strip()

waste_per_meal = (prediction / meals) * 1000
temperature = float(selected_row.get("temperature_C", 0) or 0)
humidity = float(selected_row.get("humidity_percent", 0) or 0)
special_event = int(selected_row.get("special_event", 0) or 0)

historical_average = df["predicted_food_waste_kg"].mean()
hist_waste_per_meal = (df["predicted_food_waste_kg"] / df["meals_served"] * 1000).mean()
difference = prediction - historical_average

if waste_per_meal >= 150:
    waste_level = "High"
    badge_class = "badge-high"
elif waste_per_meal >= 100:
    waste_level = "Moderate"
    badge_class = "badge-moderate"
else:
    waste_level = "Low"
    badge_class = "badge-low"

# ==================================================
# KPI OVERVIEW
# ==================================================

st.divider()
col_head, col_badge = st.columns([4, 1])
with col_head:
    st.markdown("## 📊 Kitchen Prediction Snapshot")
with col_badge:
    st.markdown(
        f"<div style='text-align:right; padding-top:12px;'>"
        f"<span class='{badge_class}'>Severity: {waste_level}</span></div>",
        unsafe_allow_html=True
    )

c1, c2, c3, c4 = st.columns(4)

c1.metric("Meals Served", f"{meals:,.0f}")
c2.metric(
    "Predicted Waste",
    f"{prediction:.2f} kg",
    delta=f"{difference:+.2f} kg vs avg",
    delta_color="inverse"
)
c3.metric(
    "Waste Per Meal",
    f"{waste_per_meal:.1f} g",
    delta=f"{waste_per_meal - hist_waste_per_meal:+.1f} g vs avg",
    delta_color="inverse"
)
c4.metric("Primary Waste Driver", category)

# ==================================================
# WASTE ASSESSMENT BANNER
# ==================================================

if waste_level == "High":
    st.error(
        f"**High Waste Alert ({waste_per_meal:.1f} g/meal):** Predicted waste exceeds the 150 g/meal threshold. "
        f"Immediate batch-size and portion adjustments are recommended."
    )
elif waste_level == "Moderate":
    st.warning(
        f"**Moderate Waste Level ({waste_per_meal:.1f} g/meal):** Waste falls between 100–150 g/meal. "
        f"Tighter demand tracking can bring this into the optimal range."
    )
else:
    st.success(
        f"**Optimal Waste Level ({waste_per_meal:.1f} g/meal):** Waste is below 100 g/meal. "
        f"Maintain current portioning and storage practices."
    )

# ==================================================
# INTERACTIVE ACTION PLAN & CHECKLIST
# ==================================================

st.divider()
st.markdown("## 💡 Tailored Operational Action Plan")

ACTION_PLANS = {
    "Preparation": {
        "icon": "🥕",
        "title": "Preparation Waste Management",
        "focus": "Pre-cooking trimming, over-prepping raw ingredients, and inaccurate batch scaling.",
        "actions": [
            "Audit vegetable and protein trimming yields before shift start.",
            "Weigh bulk raw ingredients using standardized recipe cards instead of visual estimation.",
            "Cross-utilize safe trimmings (stocks, gravies, side dishes) within the same day.",
            "Cap pre-prep batches at 85% of forecasted headcount and prep remaining 15% on demand."
        ]
    },
    "Plate": {
        "icon": "🍽️",
        "title": "Plate Waste Management",
        "focus": "Unfinished food left on student/customer plates after service.",
        "actions": [
            "Offer half-portion or 'light meal' options for high-starch sides (rice, flatbreads).",
            "Track the top 2 most-returned items at the dish-drop station today.",
            "Serve sauces, chutneys, and accompaniments on the side rather than pre-plated.",
            "Collect quick post-meal feedback on seasoning or menu items with high plate returns."
        ]
    },
    "Serving": {
        "icon": "🥣",
        "title": "Serving & Counter Waste Management",
        "focus": "Prepared food left unserved in chafing dishes or counters at service close.",
        "actions": [
            "Switch to half-size hotel pans during the final 45 minutes of meal service.",
            "Stagger final cooking batches based on real-time dining hall footfall.",
            "Improve communication between counter servers and kitchen line cooks on pan levels.",
            "Log end-of-shift unserved pan weights to calibrate next week's menu forecast."
        ]
    }
}

plan = ACTION_PLANS.get(category)

if plan:
    st.markdown(f"""
    <div class="recommendation-card">
        <h3>{plan['icon']} {plan['title']}</h3>
        <p style="margin-bottom:0;"><strong>Operational Focus:</strong> {plan['focus']}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Shift Execution Checklist** *(Check off actions as your team implements them)*")
    completed_count = 0
    for i, action in enumerate(plan["actions"]):
        if st.checkbox(action, key=f"chk_{selected_idx}_{category}_{i}"):
            completed_count += 1

    progress = completed_count / len(plan["actions"])
    st.progress(progress, text=f"Action Plan Readiness: {completed_count}/{len(plan['actions'])} tasks completed ({int(progress * 100)}%)")
else:
    st.info(f"No specific playbook configured for category '{category}'. Review general kitchen logs.")

# ==================================================
# ENVIRONMENTAL & CONTEXTUAL INSIGHTS (2-COLUMN)
# ==================================================

st.divider()
st.markdown("## 🌤️ Environmental & Operational Context")

env_col1, env_col2 = st.columns(2)

with env_col1:
    st.markdown("### Storage & Climate Conditions")
    if temperature >= 30:
        st.warning(
            f"**High Ambient Temperature ({temperature:.1f}°C):** Accelerates spoilage of dairy, "
            "cut produce, and cooked grains. Verify chiller temperatures and minimize counter exposure."
        )
    elif temperature > 0:
        st.info(
            f"**Normal Temperature ({temperature:.1f}°C):** Maintain standard cold-chain and "
            "hot-holding temperature logs."
        )
    else:
        st.info("Temperature data not recorded for this run. Maintain standard storage checks.")

    if humidity >= 70:
        st.warning(
            f"**High Humidity ({humidity:.0f}%):** Dry goods, breads, and batters absorb moisture faster. "
            "Seal dry bins tightly and reduce open-air prep quantities."
        )
    elif humidity > 0:
        st.info(
            f"**Normal Humidity ({humidity:.0f}%):** Standard dry-storage ventilation is sufficient."
        )

with env_col2:
    st.markdown("### Demand & Historical Benchmark")
    if special_event == 1:
        st.warning(
            "**Special Event Flagged:** Attendance patterns fluctuate sharply during campus/special events. "
            "Confirm final RSVP or headcount 2 hours prior to bulk cooking."
        )
    else:
        st.info(
            "**Regular Service Day:** Demand follows baseline weekday/weekend attendance patterns."
        )

    if difference > 0:
        st.warning(
            f"**Above Historical Average (+{difference:.2f} kg):** Current prediction ({prediction:.2f} kg) "
            f"is higher than your historical mean ({historical_average:.2f} kg)."
        )
    elif difference < 0:
        st.success(
            f"**Below Historical Average ({difference:.2f} kg):** Current prediction ({prediction:.2f} kg) "
            f"outperforms your historical mean ({historical_average:.2f} kg)."
        )
    else:
        st.info(f"**Matches Historical Average:** Prediction equals your mean of {historical_average:.2f} kg.")

# ==================================================
# REDUCTION IMPACT SIMULATOR
# ==================================================

st.divider()
st.markdown("## 🎯 Waste Reduction Target Simulator")
st.caption("Estimate food, cost, and carbon savings if recommended kitchen actions achieve your reduction goal.")

sim_col1, sim_col2 = st.columns([1, 2])

with sim_col1:
    target_reduction_pct = st.slider(
        "Target Waste Reduction (%)",
        min_value=5,
        max_value=50,
        value=20,
        step=5
    )
    cost_per_kg = st.number_input(
        "Estimated Food Cost (₹ per kg)",
        min_value=10,
        max_value=1000,
        value=120,
        step=10
    )

saved_kg = prediction * (target_reduction_pct / 100.0)
saved_cost = saved_kg * cost_per_kg
# Standard food waste emission factor (~2.5 kg CO2e per kg food waste)
saved_co2 = saved_kg * 2.5

with sim_col2:
    m1, m2, m3 = st.columns(3)
    m1.metric("Food Saved", f"{saved_kg:.2f} kg", f"-{target_reduction_pct}% waste")
    m2.metric("Estimated Cost Saved", f"₹{saved_cost:,.0f}", "Per shift")
    m3.metric("CO₂e Prevented", f"{saved_co2:.2f} kg", "Carbon footprint")

# ==================================================
# SUMMARY & EXPORT
# ==================================================

st.divider()
st.markdown("## 📝 Recommendation Summary")

summary_text = f"""WASTEWISE AI - OPERATIONAL RECOMMENDATION BRIEF
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
--------------------------------------------------
Meals Served:           {meals:,.0f}
Predicted Food Waste:   {prediction:.2f} kg
Waste Per Meal:         {waste_per_meal:.1f} g ({waste_level} Severity)
Primary Waste Category: {category}
Historical Avg Waste:   {historical_average:.2f} kg ({difference:+.2f} kg variance)

PRIORITY ACTIONS ({category.upper()}):
""" + ("\n".join([f"- [ ] {a}" for a in plan["actions"]]) if plan else "- Review general kitchen logs.") + f"""

TARGET IMPACT ({target_reduction_pct}% Reduction):
- Food Saved: {saved_kg:.2f} kg
- Cost Saved: INR {saved_cost:,.0f}
- CO2e Prevented: {saved_co2:.2f} kg
"""

sum_col1, sum_col2 = st.columns([3, 1])
with sum_col1:
    st.write(f"**Current waste assessment:** {waste_level} ({waste_per_meal:.1f} g/meal)")
    st.write(f"**Highest priority category:** {category} | **Latest predicted waste:** {prediction:.2f} kg")
with sum_col2:
    st.download_button(
        label="📥 Download Action Brief",
        data=summary_text,
        file_name=f"wastewise_recommendations_{category.lower()}.txt",
        mime="text/plain",
        use_container_width=True
    )

st.caption(
    "Waste levels use application-defined thresholds, not independently validated benchmarks. "
    "Recommendations are operational guidance. Predictions are estimates, not measured waste."
)
st.caption("WasteWise AI 2.0 | Smart Sustainability Recommendations")