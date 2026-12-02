# AutoSelect ML — Sales Prediction & Model Comparison

## 📌 Project Overview

**AutoSelect ML** is a Machine Learning web application that compares multiple algorithms to identify which one predicts sales most accurately on a given test dataset.

Users can upload historical sales data, evaluate different ML models, compare their performance, and download the results through an interactive dashboard.

The project demonstrates how Machine Learning can support data-driven business decisions.

## 🎯 Key Features

- **Sales Data Upload:** Import sales data from CSV or Excel files.
- **Data Preparation:** Process dates, aggregate sales monthly, and create historical features.
- **Multiple ML Algorithms:** Compare several regression algorithms on the same dataset.
- **Automatic Model Selection:** Identify the model with the lowest Mean Absolute Error (MAE) on the test period.
- **Performance Comparison:** Display MAE and RMSE for each model.
- **Interactive Dashboard:** View model comparison tables, charts, and prediction results.
- **Export Results:** Download model comparison and prediction reports as CSV files.

## 🤖 Machine Learning Algorithms

The application compares the following algorithms:

1. Previous-Month Baseline
2. Linear Regression
3. Random Forest Regressor
4. Extra Trees Regressor
5. Gradient Boosting Regressor
6. Histogram-Based Gradient Boosting
7. XGBoost Regressor, when available

The application selects the candidate with the lowest MAE on the same chronological test period.

## ⚙️ Technology Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Web Application:** Streamlit
- **Data Input:** CSV and Excel
- **Visualization:** Streamlit charts

## 🔄 How It Works

1. Upload a sales dataset or use the included sample dataset.
2. Validate and prepare the historical sales records.
3. Create features such as previous-month sales and rolling averages.
4. Train and evaluate multiple regression algorithms.
5. Compare the models using MAE and RMSE.
6. Select the model with the lowest MAE on the test period.
7. Visualize actual versus predicted sales and download the results.

## 📊 Model Evaluation

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted sales.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors more heavily.

Lower values generally indicate better predictions when models are evaluated on the same observations.

## 🚀 How to Run

### Quick Start — Windows

1. Extract the project folder.
2. Double-click `run_app.bat`.
3. Wait for the application to start.
4. Open the local web page if your browser does not open automatically: `http://localhost:8501`

The Python environment and dependencies must be set up before the first run.

### First-Time Setup

Open the project folder in VS Code and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then double-click `run_app.bat`.

## 📁 Project Structure

```text
AutoSelect_ML_Sales_Prediction/
│
├── app.py
├── run_app.bat
├── requirements.txt
├── README.md
├── INTERVIEW_GUIDE.md
│
└── data/
    └── sample_sales.csv
```

## ⚠️ Current Limitations

- The included dataset contains synthetic sample data.
- Model performance depends on data quality and the amount of historical information available.
- The current version evaluates predictions on historical test periods; it does not yet generate validated future-month forecasts.
- The selected model is best only according to the current evaluation setup and is not guaranteed to perform best on future data.

## 🔮 Future Enhancements

- Generate genuine future sales forecasts.
- Implement rolling-origin validation for more reliable model comparison.
- Add product-wise and region-wise forecasting improvements.
- Provide forecast confidence ranges where appropriate.
- Add business insights and automated report generation.

## 💼 Business Value

The project demonstrates how businesses can compare predictive models, understand forecast errors, and use historical sales data to support planning and decision-making.

## 👨‍💻 Learning Outcomes

This project provides practical experience in:

- Data preprocessing and feature engineering
- Regression algorithms and model selection
- Time-aware model validation
- Model evaluation and error analysis
- Interactive dashboard development
- Communicating Machine Learning results in business terms

**Project Type:** Machine Learning | Regression | Sales Analytics | Model Comparison
