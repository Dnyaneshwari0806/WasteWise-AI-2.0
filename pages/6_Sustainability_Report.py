
import streamlit as st
import pandas as pd
import os
from datetime import datetime
from io import BytesIO

st.set_page_config(
    page_title="Sustainability Report | WasteWise AI",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Sustainability Impact Report")
st.caption("A data-driven summary of kitchen food waste and monitoring activity.")

HISTORY_FILE = "data/prediction_history.csv"
ACTUAL_FILE = "data/actual_waste.csv"

if not os.path.exists(HISTORY_FILE):
    st.warning("No prediction history found. Make predictions first.")
    st.stop()

predictions = pd.read_csv(HISTORY_FILE)

if predictions.empty:
    st.warning("Prediction history is empty.")
    st.stop()

predicted_total = pd.to_numeric(
    predictions["predicted_food_waste_kg"], errors="coerce"
).sum()

meals_total = pd.to_numeric(
    predictions["meals_served"], errors="coerce"
).sum()

actual_df = pd.DataFrame()

if os.path.exists(ACTUAL_FILE):
    actual_df = pd.read_csv(ACTUAL_FILE)

if not actual_df.empty:
    actual_total = pd.to_numeric(
        actual_df["actual_food_waste_kg"], errors="coerce"
    ).sum()

    average_error = pd.to_numeric(
        actual_df["absolute_error_kg"], errors="coerce"
    ).mean()
else:
    actual_total = None
    average_error = None

# Summary metrics
st.subheader("📊 Project Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Total Predictions", len(predictions))
col2.metric("Meals Represented", f"{meals_total:,.0f}")
col3.metric("Total Predicted Waste", f"{predicted_total:,.2f} kg")

if actual_total is not None:
    col1, col2 = st.columns(2)
    col1.metric("Recorded Actual Waste", f"{actual_total:,.2f} kg")
    col2.metric("Average Prediction Error", f"{average_error:.2f} kg")

# Waste breakdown
st.divider()
st.subheader("📈 Waste Monitoring")

if "waste_category" in predictions.columns:
    category_data = predictions.groupby("waste_category")[
        "predicted_food_waste_kg"
    ].sum().sort_values(ascending=False)

    st.bar_chart(category_data)

# Sustainability insights
st.divider()
st.subheader("💡 Sustainability Insights")

st.write(
    f"Your application has generated {len(predictions)} food waste predictions "
    f"covering {meals_total:,.0f} meals."
)

if actual_total is not None:
    st.write(
        f"Actual waste has been recorded for {len(actual_df)} prediction records, "
        f"totalling {actual_total:,.2f} kg."
    )
    st.write(
        f"The average absolute prediction error across these records is "
        f"{average_error:.2f} kg."
    )
else:
    st.info(
        "Actual waste measurements are not available yet. "
        "Record measured waste in the Actual vs Predicted page "
        "to evaluate real-world performance."
    )

st.caption(
    "Predicted waste is a model estimate, not measured waste. "
    "This report does not calculate verified waste reduction or environmental savings."
)

# Excel report
st.divider()
st.subheader("📥 Download Report")

output = BytesIO()

with pd.ExcelWriter(output, engine="openpyxl") as writer:
    predictions.to_excel(
        writer, sheet_name="Predictions", index=False
    )

    if not actual_df.empty:
        actual_df.to_excel(
            writer, sheet_name="Actual Measurements", index=False
        )

summary = pd.DataFrame({
    "Metric": [
        "Total Predictions",
        "Total Meals Represented",
        "Total Predicted Waste (kg)",
        "Total Actual Waste (kg)"
    ],
    "Value": [
        len(predictions),
        meals_total,
        predicted_total,
        actual_total if actual_total is not None else "Not recorded"
    ]
})

with pd.ExcelWriter(output, engine="openpyxl") as writer:
    summary.to_excel(writer, sheet_name="Summary", index=False)
    predictions.to_excel(writer, sheet_name="Predictions", index=False)

    if not actual_df.empty:
        actual_df.to_excel(
            writer, sheet_name="Actual Measurements", index=False
        )

st.download_button(
    label="📥 Download Sustainability Report (Excel)",
    data=output.getvalue(),
    file_name=f"WasteWise_Sustainability_Report_{datetime.now():%Y%m%d}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)
