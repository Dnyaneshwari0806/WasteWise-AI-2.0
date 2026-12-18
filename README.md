# WasteWise AI ♻️
### AI-Powered Food Waste Prediction and Sustainability Dashboard

WasteWise AI is a machine learning-based application designed to help college messes, restaurants, hostels, and cafeterias predict food waste using daily kitchen and operational data.

The application provides food waste predictions, historical analytics, and actionable recommendations to support better food preparation and reduce unnecessary food waste.

## Key Features

- **Food Waste Prediction:** Predicts expected food waste in kilograms using kitchen inputs.
- **Analytics Dashboard:** Visualizes prediction history and waste trends.
- **Smart Recommendations:** Provides suggestions based on predicted waste and kitchen conditions.
- **Model Evaluation:** Compares machine learning models using validation metrics.
- **Sustainability Insights:** Presents waste-per-meal estimates and historical comparisons.
- **Prediction History:** Stores prediction records in CSV format.
- **Sustainability Reporting:** Provides an overview of recorded predictions.

## Machine Learning Models

The following regression models were evaluated:

- Random Forest Regressor
- Extra Trees Regressor
- XGBoost Regressor

### Model Performance

| Model | MAE (kg) | RMSE (kg) | R² |
|---|---:|---:|---:|
| Random Forest | 5.285 | 8.299 | 0.8942 |
| Extra Trees | 5.196 | 8.499 | 0.8890 |
| XGBoost | **4.844** | **7.717** | **0.9085** |

**Selected model: XGBoost**

The XGBoost model achieved the best validation performance among the evaluated models.

*Note: R² is a coefficient of determination, not prediction accuracy. Validation results do not guarantee the same performance on real-world kitchen data.*

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Storage | Joblib |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Data Storage | CSV |

## Project Structure

```text
WasteWise-AI/
│
├── app.py
├── predict.py
├── requirements.txt
├── README.md
│
├── pages/
│   ├── 1_Predict.py
│   ├── 2_Analytics.py
│   ├── 3_Recommendations.py
│   └── 6_Sustainability_Report.py
│
├── data/
│   ├── train.csv
│   └── prediction_history.csv
│
├── models/
│   └── best_model.joblib
│
├── reports/
│   └── model_comparison.csv
│
├── src/
│   └── train_model.py
│
└── tests/
    └── test_prediction.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd "WasteWise-AI 2.0"
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Training

To retrain the machine learning model:

```bash
python src/train_model.py
```

The trained model is saved in the `models/` directory.

## Testing

Run the prediction tests:

```bash
python tests/test_prediction.py
```

## Future Improvements

- Integrate real-time kitchen and attendance data.
- Collect actual food waste measurements for improved model training.
- Add cloud-based database storage.
- Implement demand forecasting.
- Introduce explainable AI to understand prediction factors.
- Add verified sustainability impact calculations.

## Application Screenshots

### Home Dashboard
![Home Dashboard](screenshots/dashboard.png)

### Food Waste Prediction
![Prediction Page](screenshots/prediction.png)

### Analytics
![Analytics Dashboard](screenshots/analytics.png)

### Smart Recommendations
![Recommendations](screenshots/recommendations.png)

### Model Performance
![Model Performance](screenshots/model_evaluation.png)

### actual_predicted
![actual_predicted](screenshots/actual_predicted.png)

### sustainablity
![sustainablity](screenshots/sustainablity.png)

## Project Impact

WasteWise AI aims to support sustainable food management by helping kitchen operators make better preparation decisions, monitor predicted waste, and identify opportunities for improvement.

**SDG Alignment:** United Nations Sustainable Development Goal 12 – Responsible Consumption and Production.

## Disclaimer

This project is an educational machine learning application. Predictions are estimates, not actual measured food waste. Recommendations are application-generated suggestions and should be evaluated against real operational data.

## Author

Developed as an academic and portfolio project focused on Machine Learning, Data Analytics, and Sustainable Development.