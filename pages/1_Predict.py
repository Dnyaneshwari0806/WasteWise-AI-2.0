
import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="WasteWise AI",
    page_icon="♻️",
    layout="wide"
)

# -----------------------------
# LOAD MODEL
# -----------------------------

MODEL_PATH = "models/best_model.joblib"

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Run src/train_model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# -----------------------------
# HEADER
# -----------------------------

st.title("♻️ WasteWise AI")
st.subheader("Smart Food Waste Prediction System")

st.write(
    "Predict daily food waste using machine learning "
    "and make smarter food preparation decisions."
)

st.divider()

# -----------------------------
# INPUT FORM
# -----------------------------

st.header("Enter Daily Kitchen Details")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Kitchen Information")

        meals_served = st.number_input(
            "Meals Served",
            min_value=1,
            value=400
        )

        kitchen_staff = st.number_input(
            "Kitchen Staff",
            min_value=1,
            value=8
        )

        staff_experience = st.selectbox(
            "Staff Experience",
            ["Beginner", "Intermediate", "Experienced"]
        )

        waste_category = st.selectbox(
            "Waste Category",
            ["Preparation", "Plate", "Serving"]
        )

        past_waste_kg = st.number_input(
            "Previous Waste (kg)",
            min_value=0.0,
            value=10.0,
            step=0.5
        )

    with col2:
        st.subheader("Environmental Information")

        temperature = st.number_input(
            "Temperature (°C)",
            value=28.0
        )

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

        day_of_week = st.selectbox(
            "Day of Week",
            [
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday", "Sunday"
            ]
        )

        special_event = st.selectbox(
            "Special Event",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        selected_date = st.date_input(
            "Date"
        )

    submitted = st.form_submit_button(
        "Predict Food Waste",
        use_container_width=True
    )

# -----------------------------
# PREDICTION
# -----------------------------

if submitted:

    input_data = pd.DataFrame([{
        "meals_served": meals_served,
        "kitchen_staff": kitchen_staff,
        "temperature_C": temperature,
        "humidity_percent": humidity,
        "day_of_week": selected_date.weekday(),
        "special_event": special_event,
        "past_waste_kg": past_waste_kg,
        "staff_experience": staff_experience,
        "waste_category": waste_category,
        "year": selected_date.year,
        "month": selected_date.month,
        "day": selected_date.day,
        "day_of_year": selected_date.timetuple().tm_yday
    }])
    

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Prevent negative predictions
    prediction = max(0, prediction)
    st.divider()

    st.header("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Food Waste",
            f"{prediction:.2f} kg"
        )

    with col2:
        st.metric(
            "Meals Served",
            f"{meals_served}"
        )

    st.info(
        f"The model estimates approximately "
        f"{prediction:.2f} kg of food waste."
    )

    # Save prediction history

    os.makedirs("data", exist_ok=True)

    history_file = "data/prediction_history.csv"

    result = input_data.copy()
    result["predicted_food_waste_kg"] = prediction

    if os.path.exists(history_file):
        result.to_csv(
            history_file,
            mode="a",
            header=False,
            index=False
        )
    else:
        result.to_csv(
            history_file,
            index=False
        )

    st.success("Prediction saved successfully!")

# -----------------------------
# FOOTER
# -----------------------------

st.divider()

st.caption(
    "WasteWise AI | Machine Learning Based Food Waste Prediction"
)
