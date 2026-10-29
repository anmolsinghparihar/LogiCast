# LogiCast — Smart Logistics & Delivery Risk Prediction

LogiCast is a machine learning project that predicts the risk of late delivery using order and shipping information. It includes a Streamlit web application where users can enter order details and receive a model prediction.

## Project Objectives

- Predict late-delivery risk using historical supply-chain data.
- Explore patterns in shipping modes and scheduled delivery duration.
- Compare Logistic Regression and Random Forest.
- Build an interactive interface for real-time predictions.

## Tech Stack

- **Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Model Persistence:** Joblib

## Machine Learning Workflow

1. Load and inspect the dataset.
2. Perform exploratory data analysis.
3. Engineer date-based features.
4. Preprocess numerical and categorical features.
5. Train and compare classification models.
6. Save the trained pipeline.
7. Use the pipeline in a Streamlit application.

## Model Performance

Results from the current test split:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 69.67% | 69.91% |
| Precision (late delivery) | 85.00% | 85.02% |
| Recall (late delivery) | 54.26% | 54.76% |
| F1-score (late delivery) | 66.24% | 66.62% |

Random Forest performed slightly better with the current feature set. These results are preliminary and do not establish production readiness.

## Features Used

- Scheduled shipping duration
- Shipping mode
- Order region
- Product category
- Market
- Order date-derived features
- Order item quantity
- Product price

Features that directly reveal the delivery outcome, such as actual shipping duration and delivery status, are excluded from model inputs.

## Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd LogiCast
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
python -m streamlit run app.py
```

## Limitations

- The current model has moderate recall for late deliveries.
- Predictions are estimates, not guaranteed delivery outcomes.
- Further chronological validation, probability calibration, and feature analysis are needed before real-world use.
- Dataset licensing and redistribution requirements should be checked before sharing the original data.

## Disclaimer

LogiCast is an educational portfolio project and is not intended to make operational delivery decisions without further validation.
