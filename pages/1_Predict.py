import streamlit as st
import pandas as pd
import joblib
import os
import textwrap
from datetime import date

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Food Waste Prediction | WasteWise AI",
    page_icon="🌱",
    layout="wide"
)

# Uncomment below once sidebar.py is created:
# from sidebar import render_sidebar
# render_sidebar()

MODEL_PATH = "models/best_model.joblib"
HISTORY_FILE = "data/prediction_history.csv"


# =====================================================
# CUSTOM CSS (UNCHANGED PALETTE & THEME)
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F6F9F6;
    font-family: Inter, sans-serif;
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

[data-testid="stSidebarNav"] {
    background-color: #103B35;
}

[data-testid="stSidebarNav"] span {
    color: #FFFFFF;
}

h1, h2, h3 {
    color: #103B35;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E3ECE5;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #527060;
}

div[data-testid="stMetricValue"] {
    color: #103B35;
}

.stButton > button {
    background-color: #14795F;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #103B35;
    color: white;
}

.context-pill {
    background-color: white;
    border: 1px solid #E3ECE5;
    border-radius: 10px;
    padding: 12px 16px;
    color: #103B35;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load machine learning model: {e}")
    st.stop()


# =====================================================
# SESSION DEFAULTS & SCENARIO PRESETS
# =====================================================

PRESETS = {
    "weekday": {
        "meals": 400,
        "staff": 8,
        "exp": "Intermediate",
        "cat": "Preparation",
        "past_waste": 10.0,
        "temp": 28.0,
        "humidity": 60.0,
        "event": False
    },
    "weekend": {
        "meals": 650,
        "staff": 10,
        "exp": "Experienced",
        "cat": "Serving",
        "past_waste": 18.5,
        "temp": 30.0,
        "humidity": 65.0,
        "event": False
    },
    "festival": {
        "meals": 950,
        "staff": 12,
        "exp": "Intermediate",
        "cat": "Plate",
        "past_waste": 32.0,
        "temp": 33.0,
        "humidity": 72.0,
        "event": True
    }
}

if "form_preset" not in st.session_state:
    st.session_state["form_preset"] = PRESETS["weekday"]


def apply_preset(preset_key):
    st.session_state["form_preset"] = PRESETS[preset_key]


# =====================================================
# PAGE HEADER
# =====================================================

st.title("🌱 Food Waste Prediction")
st.caption(
    "Predict kitchen food waste using machine learning "
    "and operational parameters."
)

st.markdown("---")


# =====================================================
# QUICK SCENARIO PRESETS
# =====================================================

st.markdown("**Quick Fill Scenarios** *(Optional presets for fast simulation)*")
p_col1, p_col2, p_col3 = st.columns(3)

with p_col1:
    if st.button("📅 Normal Weekday", use_container_width=True):
        apply_preset("weekday")
with p_col2:
    if st.button("🍽️ High-Footfall Weekend", use_container_width=True):
        apply_preset("weekend")
with p_col3:
    if st.button("🎉 Special Event / Festival", use_container_width=True):
        apply_preset("festival")

preset = st.session_state["form_preset"]

st.markdown("")


# =====================================================
# INPUT SECTION
# =====================================================

st.subheader("📋 Kitchen Operational Details")

col1, col2 = st.columns(2)

exp_options = ["Beginner", "Intermediate", "Experienced"]
cat_options = ["Preparation", "Plate", "Serving"]

with col1:
    meals_served = st.number_input(
        "🍽️ Meals Served",
        min_value=1,
        max_value=100000,
        value=int(preset["meals"]),
        step=10
    )

    kitchen_staff = st.number_input(
        "👨‍🍳 Kitchen Staff",
        min_value=1,
        max_value=1000,
        value=int(preset["staff"])
    )

    staff_experience = st.selectbox(
        "Staff Experience",
        exp_options,
        index=exp_options.index(preset["exp"])
    )

    waste_category = st.selectbox(
        "Waste Category",
        cat_options,
        index=cat_options.index(preset["cat"])
    )

    past_waste_kg = st.number_input(
        "Previous Food Waste (kg)",
        min_value=0.0,
        max_value=100000.0,
        value=float(preset["past_waste"]),
        step=0.5
    )

with col2:
    temperature_C = st.number_input(
        "🌡️ Temperature (°C)",
        min_value=-20.0,
        max_value=60.0,
        value=float(preset["temp"]),
        step=0.5
    )

    humidity_percent = st.number_input(
        "💧 Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=float(preset["humidity"]),
        step=1.0
    )

    selected_date = st.date_input(
        "📅 Operating Date",
        value=date.today()
    )

    special_event = st.checkbox(
        "🎉 Special Event / Festival Day",
        value=bool(preset["event"])
    )

    # Live operational context pill
    meals_per_staff = meals_served / kitchen_staff
    day_name = selected_date.strftime("%A")
    st.markdown(
        f"<div class='context-pill'>"
        f"<b>Live Shift Context:</b> {day_name} &nbsp;|&nbsp; "
        f"<b>Workload:</b> {meals_per_staff:.1f} meals/staff"
        f"</div>",
        unsafe_allow_html=True
    )

st.markdown("---")


# =====================================================
# PREDICTION BUTTON
# =====================================================

predict_button = st.button(
    "🔮 Generate Food Waste Prediction",
    use_container_width=True
)


# =====================================================
# HELPER: BUILD MODEL FEATURE ROW
# =====================================================

def build_feature_df(meals, staff, temp, humidity, op_date, event_flag, past_waste, exp, category):
    return pd.DataFrame([{
        "meals_served": meals,
        "kitchen_staff": staff,
        "temperature_C": temp,
        "humidity_percent": humidity,
        "day_of_week": op_date.weekday(),
        "special_event": int(event_flag),
        "past_waste_kg": past_waste,
        "staff_experience": exp,
        "waste_category": category,
        "year": op_date.year,
        "month": op_date.month,
        "day": op_date.day,
        "day_of_year": op_date.timetuple().tm_yday
    }])


# =====================================================
# GENERATE & LOG PREDICTION
# =====================================================

if predict_button:
    try:
        input_data = build_feature_df(
            meals_served,
            kitchen_staff,
            temperature_C,
            humidity_percent,
            selected_date,
            special_event,
            past_waste_kg,
            staff_experience,
            waste_category
        )

        prediction = max(0.0, float(model.predict(input_data)[0]))
        waste_per_meal = (prediction / meals_served) * 1000
        waste_delta = prediction - past_waste_kg

        # Save prediction safely to CSV
        os.makedirs("data", exist_ok=True)
        result_data = input_data.copy()
        result_data["date"] = selected_date.strftime("%Y-%m-%d")
        result_data["predicted_food_waste_kg"] = prediction

        if os.path.exists(HISTORY_FILE) and os.path.getsize(HISTORY_FILE) > 0:
            existing_cols = pd.read_csv(HISTORY_FILE, nrows=0).columns.tolist()
            # Align columns if existing CSV has a specific column order
            for col in existing_cols:
                if col not in result_data.columns:
                    result_data[col] = None
            result_data = result_data[existing_cols]
            result_data.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
        else:
            result_data.to_csv(HISTORY_FILE, index=False)

        # Store full inputs in session state for What-If simulation
        st.session_state["latest_prediction"] = {
            "prediction": prediction,
            "meals": meals_served,
            "staff": kitchen_staff,
            "temp": temperature_C,
            "humidity": humidity_percent,
            "op_date": selected_date,
            "event": special_event,
            "past_waste": past_waste_kg,
            "exp": staff_experience,
            "waste_per_meal": waste_per_meal,
            "waste_delta": waste_delta,
            "category": waste_category,
            "operating_date": selected_date.strftime("%d %B %Y")
        }

        st.success("✓ Prediction generated and saved to history!")

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# =====================================================
# DISPLAY PREDICTION RESULTS
# =====================================================

if "latest_prediction" in st.session_state:

    result = st.session_state["latest_prediction"]

    prediction = result["prediction"]
    meals_served = result["meals"]
    waste_per_meal = result["waste_per_meal"]
    waste_delta = result["waste_delta"]
    waste_category = result["category"]
    operating_date = result["operating_date"]

    st.markdown("---")

    st.markdown(
        """
        <div style="
            background-color:#14795F;
            color:white;
            display:inline-block;
            padding:7px 15px;
            border-radius:20px;
            font-size:13px;
            font-weight:600;
            margin-bottom:12px;
        ">
            ✓ PREDICTION GENERATED
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("📊 Prediction Results")
    st.caption("Your machine learning model has generated the following estimate.")

    # =================================================
    # MAIN PREDICTION CARD
    # =================================================

    prediction_html = "".join(
        line.lstrip()
        for line in textwrap.dedent(f"""\
            <div style="
                background: linear-gradient(135deg, #103B35, #14795F);
                padding: 28px;
                border-radius: 18px;
                margin-top: 15px;
            ">
                <p style="
                    color:#D5F5DF;
                    font-size:14px;
                    font-weight:600;
                    margin-bottom:8px;
                ">
                    PREDICTED FOOD WASTE
                </p>

                <h1 style="
                    color:white;
                    font-size:46px;
                    margin:0;
                ">
                    {prediction:.2f} kg
                </h1>

                <p style="
                    color:#D5F5DF;
                    margin-top:10px;
                ">
                    Estimated food waste for {meals_served:,} meals ({waste_per_meal:.1f} g per meal).
                </p>

                <hr style="border-color:#70B58D;">

                <p style="
                    color:#E0F5E7;
                    font-size:13px;
                    margin-bottom:0;
                ">
                    Category: <b>{waste_category}</b>
                    &nbsp; | &nbsp;
                    Operating Date: <b>{operating_date}</b>
                    &nbsp; | &nbsp;
                    Change vs Previous Waste: <b>{waste_delta:+.2f} kg</b>
                </p>
            </div>
        """).splitlines()
    )

    st.markdown(prediction_html, unsafe_allow_html=True)

    # =================================================
    # KPI METRICS
    # =================================================

    st.markdown("")
    st.subheader("📈 Prediction Overview")

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric("Meals Served", f"{meals_served:,}")

    with metric2:
        st.metric(
            "Predicted Waste",
            f"{prediction:.2f} kg",
            delta=f"{waste_delta:+.2f} kg vs prev",
            delta_color="inverse"
        )

    with metric3:
        st.metric("Waste Per Meal", f"{waste_per_meal:.1f} g")

    with metric4:
        est_co2 = prediction * 2.5
        st.metric("Est. Carbon Impact", f"{est_co2:.1f} kg CO₂e")

    # =================================================
    # INTERACTIVE WHAT-IF SIMULATOR (NON-SAVING)
    # =================================================

    st.markdown("---")
    st.subheader("🎛️ Interactive What-If Simulator")
    st.caption(
        "Adjust staffing or meal volume below to preview how operational changes "
        "affect predicted waste (does not overwrite saved history)."
    )

    sim_c1, sim_c2 = st.columns(2)
    with sim_c1:
        sim_meals = st.slider(
            "Simulate Meals Served",
            min_value=max(10, int(meals_served * 0.5)),
            max_value=int(meals_served * 1.5) + 50,
            value=int(meals_served),
            step=10
        )
    with sim_c2:
        sim_staff = st.slider(
            "Simulate Kitchen Staff",
            min_value=1,
            max_value=max(20, int(result["staff"] * 2)),
            value=int(result["staff"]),
            step=1
        )

    sim_df = build_feature_df(
        sim_meals,
        sim_staff,
        result["temp"],
        result["humidity"],
        result["op_date"],
        result["event"],
        result["past_waste"],
        result["exp"],
        waste_category
    )
    sim_pred = max(0.0, float(model.predict(sim_df)[0]))
    sim_diff = sim_pred - prediction

    s_m1, s_m2 = st.columns(2)
    s_m1.metric(
        "Simulated Food Waste",
        f"{sim_pred:.2f} kg",
        delta=f"{sim_diff:+.2f} kg vs baseline",
        delta_color="inverse"
    )
    s_m2.metric(
        "Simulated Waste Per Meal",
        f"{(sim_pred / sim_meals) * 1000:.1f} g"
    )

    # =================================================
    # WASTE ASSESSMENT & NEXT STEP
    # =================================================

    st.markdown("---")
    st.subheader("🔍 Waste Assessment")

    if waste_per_meal >= 150:
        st.error(
            "High predicted waste per meal (≥ 150 g/meal). "
            "Immediate review of kitchen operations is recommended."
        )
    elif waste_per_meal >= 100:
        st.warning(
            "Moderate predicted waste per meal (100–150 g/meal). "
            "Monitor preparation and serving practices."
        )
    else:
        st.success(
            "Relatively low predicted waste per meal (< 100 g/meal). "
            "Continue monitoring kitchen operations."
        )

    st.page_link(
        "pages/3_Recommendations.py",
        label="View Full Action Plan & Savings Simulator in Smart Recommendations →",
        icon="💡"
    )

    # =================================================
    # DISCLAIMER AND FOOTER
    # =================================================

    st.markdown("---")
    st.caption(
        "Note: Predictions are estimates generated by the trained model. "
        "Waste assessment thresholds are application-defined heuristics, "
        "not validated industry benchmarks."
    )
    st.caption(
        "WasteWise AI | Smart Food Waste Prediction & Sustainability Analytics"
    )