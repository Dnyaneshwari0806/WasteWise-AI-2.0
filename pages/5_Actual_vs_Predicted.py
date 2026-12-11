
import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="Actual vs Predicted | WasteWise AI",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Actual vs Predicted Waste")
st.caption("Compare AI predictions with measured kitchen food waste.")

HISTORY_FILE = "data/prediction_history.csv"
ACTUAL_FILE = "data/actual_waste.csv"

if not os.path.exists(HISTORY_FILE):
    st.warning("No prediction history found. Make a prediction first.")
    st.stop()

predictions = pd.read_csv(HISTORY_FILE)

if predictions.empty:
    st.warning("Prediction history is empty.")
    st.stop()

predictions["prediction_id"] = predictions.index

st.subheader("Select a Prediction")

selected_id = st.selectbox(
    "Choose prediction record",
    predictions["prediction_id"],
    format_func=lambda x: (
        f"Record {x + 1} | "
        f"{predictions.loc[x, 'meals_served']} meals | "
        f"{predictions.loc[x, 'predicted_food_waste_kg']:.2f} kg predicted"
    )
)

selected = predictions.loc[selected_id]

predicted_waste = float(selected["predicted_food_waste_kg"])

st.metric("Predicted Food Waste", f"{predicted_waste:.2f} kg")

st.divider()
st.subheader("Enter Actual Food Waste")

with st.form("actual_waste_form"):
    actual_waste = st.number_input(
        "Measured actual food waste (kg)",
        min_value=0.0,
        step=0.1,
        format="%.2f"
    )

    notes = st.text_input(
        "Notes (optional)",
        placeholder="Example: Measured after lunch service"
    )

    submitted = st.form_submit_button("Save Actual Waste")

    if submitted:
        if actual_waste <= 0:
            st.error("Enter an actual waste value greater than zero.")
        else:
            record = pd.DataFrame([{
                "prediction_id": int(selected_id),
                "meals_served": selected["meals_served"],
                "predicted_food_waste_kg": predicted_waste,
                "actual_food_waste_kg": actual_waste,
                "absolute_error_kg": abs(predicted_waste - actual_waste),
                "notes": notes
            }])

            os.makedirs("data", exist_ok=True)

            if os.path.exists(ACTUAL_FILE):
                existing = pd.read_csv(ACTUAL_FILE)

                if int(selected_id) in existing["prediction_id"].values:
                    st.error("Actual waste is already recorded for this prediction.")
                else:
                    record.to_csv(
                        ACTUAL_FILE,
                        mode="a",
                        header=False,
                        index=False
                    )
                    st.success("Actual waste recorded successfully!")
            else:
                record.to_csv(ACTUAL_FILE, index=False)
                st.success("Actual waste recorded successfully!")

# Show evaluation history
st.divider()
st.subheader("📊 Real-World Evaluation History")

if os.path.exists(ACTUAL_FILE):
    actual_df = pd.read_csv(ACTUAL_FILE)

    if not actual_df.empty:
        actual_df["absolute_error_kg"] = pd.to_numeric(
            actual_df["absolute_error_kg"],
            errors="coerce"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Recorded Samples", len(actual_df))

        col2.metric(
            "Average Absolute Error",
            f"{actual_df['absolute_error_kg'].mean():.2f} kg"
        )

        col3.metric(
            "Total Actual Waste",
            f"{actual_df['actual_food_waste_kg'].sum():.2f} kg"
        )

        st.dataframe(actual_df, use_container_width=True)

        st.subheader("Predicted vs Actual")

        chart_df = actual_df[
            ["predicted_food_waste_kg", "actual_food_waste_kg"]
        ].copy()

        chart_df.index = [
            f"Record {i + 1}" for i in range(len(chart_df))
        ]

        st.line_chart(chart_df)

        csv = actual_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Evaluation Data",
            data=csv,
            file_name="actual_vs_predicted.csv",
            mime="text/csv"
        )
    else:
        st.info("No actual waste records available yet.")
else:
    st.info("Record actual food waste to begin real-world evaluation.")
