# ðŸšš LogiCast â€” Smart Logistics & Delivery Risk Prediction

\<p align="center">
&#x20; \<strong>Predict delivery risk. Understand logistics patterns. Make data-informed decisions.\</strong>
\</p>

\<p align="center">
&#x20; \<a href="[https://logicast.streamlit.app/](https://logicast.streamlit.app/)">ðŸŒ Live Demo\</a> â€¢
&#x20; \<a href="[https://github.com/anmolsinghparihar/LogiCast](https://github.com/anmolsinghparihar/LogiCast)">ðŸ’» GitHub Repository\</a>
\</p>

LogiCast is a machine learning application that estimates the risk of late shipment delivery using order and shipping information. Built with **Python, Scikit-learn, and Streamlit**, it combines an interactive prediction interface with logistics analytics and model evaluation.

> **Note:** LogiCast provides estimated model outputs for learning and analysis. It does not guarantee actual delivery outcomes.

---

## ðŸ“Œ Table of Contents

- [Project Overview](#-project-overview)
- [Features](#-features)
- [Live Application](#-live-application)
- [Dataset](#-dataset)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Model Architecture](#-model-architecture)
- [Model Performance](#-model-performance)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [How to Use](#-how-to-use)
- [Limitations](#ï¸-limitations)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## ðŸŽ¯ Project Overview

Late deliveries can affect customer satisfaction, inventory planning, and supply-chain operations.

LogiCast explores how historical supply-chain data can be used to identify shipment patterns and estimate whether a shipment may be at risk of late delivery.

The application has three main sections:

1. **Predict:** Enter shipment details or use a sample order to generate a delivery-risk estimate.
2. **Insights:** Explore delivery patterns, shipping-mode statistics, and feature importance.
3. **About the Model:** Understand the model pipeline, input features, evaluation metrics, and limitations.

## âœ¨ Features

- **Interactive delivery-risk prediction:** Generate predictions using shipment and order details.
- **Quick-start examples:** Try predefined First Class and Standard Class shipment examples.
- **Model score visualization:** View the model score and its displayed risk classification.
- **Logistics analytics:** Explore order statistics and late-delivery rates by shipping mode.
- **Feature importance:** Inspect feature-importance scores from the trained Random Forest model.
- **Model information:** Review the preprocessing pipeline, selected input features, and evaluation metrics.
- **Interactive dashboard:** Navigate prediction, insights, and model information in a Streamlit interface.
- **CSV insights:** Access aggregated analytics exported as CSV files.

## ðŸŒ Live Application

[https://logicast.streamlit.app/](https://logicast.streamlit.app/)

The application is deployed using Streamlit Community Cloud and can be accessed through a web browser on desktop and mobile devices.

## ðŸ–¥ï¸ Application Screenshots

### 1. Prediction Dashboard

![LogiCast prediction dashboard](screenshots/01-prediction-dashboard.png)



### 2. Prediction Result

![LogiCast prediction result](screenshots/02-prediction-result.png)



The example displays a model score of **30.7%** and the classification **No Late Risk**. This score is a model output, not a calibrated probability.

### 3. Logistics Data Insights

![Logistics data insights](screenshots/03-logistics-insights.png)



### 4. Shipping Analysis and Feature Importance

![Shipping analysis and feature importance](screenshots/04-shipping-analysis-feature-importance.png)



### 5. Model Architecture

![LogiCast model architecture](screenshots/05-model-architecture.png)



### 6. Model Input Features and Evaluation

![Model input features and evaluation](screenshots/06-model-features-evaluation.png)



### 7. Dataset Information and Limitations

![Dataset information and limitations](screenshots/07-dataset-information-limitations.png)



### 8. Dashboard Overview

![LogiCast dashboard overview](screenshots/08-dashboard-overview.png)



### 9. Model Metrics

![Model metrics](screenshots/09-model-metrics-sidebar.png)



---

## ðŸ“Š Dataset

LogiCast uses the **DataCo Supply Chain Dataset**.

| Dataset detail    |                 Value |
| ----------------- | --------------------: |
| Total records     |               180,519 |
| Original columns  |                    53 |
| Prediction target |  `Late_delivery_risk` |
| Problem type      | Binary classification |

The application uses 11 selected input features:

1. Days for shipment (scheduled)
2. Order Day of Week
3. Order Month
4. Order Day
5. Is Weekend
6. Order Item Quantity
7. Order Item Product Price
8. Shipping Mode
9. Order Region
10. Category Name
11. Market

These features represent shipment schedules, order timing, product information, and shipping context.

## âš™ï¸ Machine Learning Workflow

The project follows a supervised machine learning workflow:

1. Load and inspect the DataCo Supply Chain dataset.
2. Explore delivery patterns and relevant shipment attributes.
3. Prepare date-based and other input features.
4. Preprocess numerical and categorical data.
5. Train and evaluate classification models.
6. Persist the trained model pipeline using Joblib.
7. Load the saved pipeline in the Streamlit application.
8. Generate predictions using user-provided shipment details.

## ðŸ§  Model Architecture

LogiCast uses a **Random Forest Classifier** inside a Scikit-learn preprocessing and prediction pipeline.

```text
              Shipment Data
                    |
                    v
             ColumnTransformer
                    |
          +---------+---------+
          |                   |
          v                   v
     StandardScaler      OneHotEncoder
          |                   |
          +---------+---------+
                    |
                    v
          Random Forest Classifier
                    |
                    v
          Late-Delivery Prediction
                    |
                    v
             Model Score
```

The preprocessing stage transforms numerical and categorical inputs before passing them to the classifier.

## ðŸ“ˆ Model Performance

The following results are from the Random Forest notebook evaluation:

| Metric       |      Score |
| ------------ | ---------: |
| Accuracy     | **69.91%** |
| Precision    | **85.02%** |
| Recall       | **54.76%** |
| F1-score     | **66.62%** |
| Test records | **36,104** |

### Understanding the metrics

- **Accuracy:** Proportion of all test predictions that were correct.
- **Precision:** Proportion of predicted late deliveries that were actually late.
- **Recall:** Proportion of actual late deliveries identified by the model.
- **F1-score:** Harmonic mean of precision and recall.

> **Evaluation note:** These metrics describe the notebook evaluation. They have not been independently recomputed from the deployed model artifact.

## ðŸ› ï¸ Technology Stack

| Technology                | Purpose                                       |
| ------------------------- | --------------------------------------------- |
| Python                    | Core programming language                     |
| Streamlit                 | Interactive web application                   |
| Pandas                    | Data handling and manipulation                |
| NumPy                     | Numerical operations                          |
| Scikit-learn              | Preprocessing, model training, and evaluation |
| Random Forest             | Classification algorithm                      |
| Joblib                    | Saving and loading the trained model          |
| Git & GitHub              | Version control and source-code hosting       |
| Streamlit Community Cloud | Application deployment                        |

## ðŸ“ Project Structure

```text
LogiCast/
â”‚
â”œâ”€â”€ app.py
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ README.md
â”œâ”€â”€ .gitignore
â”‚
â”œâ”€â”€ data/
â”‚   â””â”€â”€ insights/
â”‚       â”œâ”€â”€ feature_importance.csv
â”‚       â””â”€â”€ shipping_mode_late_rate.csv
â”‚
â”œâ”€â”€ models/
â”‚   â””â”€â”€ logicast_model.joblib
â”‚
â”œâ”€â”€ notebooks/
â”‚   â””â”€â”€ 01_data_inspection.ipynb
â”‚
â””â”€â”€ screenshots/
    â”œâ”€â”€ 01-prediction-dashboard.png
    â”œâ”€â”€ 02-prediction-result.png
    â”œâ”€â”€ 03-logistics-insights.png
    â”œâ”€â”€ 04-shipping-analysis-feature-importance.png
    â”œâ”€â”€ 05-model-architecture.png
    â”œâ”€â”€ 06-model-features-evaluation.png
    â”œâ”€â”€ 07-dataset-information-limitations.png
    â”œâ”€â”€ 08-dashboard-overview.png
    â””â”€â”€ 09-model-metrics-sidebar.png
```

The original dataset is excluded from Git to avoid committing a large data file. Ensure the trained model artifact and required insight files are available when running the application.

## ðŸš€ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/anmolsinghparihar/LogiCast.git
cd LogiCast
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL provided by Streamlit, normally:

```text
http://localhost:8501
```

> **Important:** The trained model artifact must be present at the expected path in the `models/` directory. Check the repository files before running the application.

## ðŸ§­ How to Use

1. Start the application.
2. Open the Predict section.
3. Select a quick-start example or enter shipment details.
4. Submit the form using **Predict Delivery Risk**.
5. Review the model score and displayed classification.
6. Open Insights to explore logistics statistics and feature importance.
7. Open About the Model to review the pipeline, features, evaluation results, and limitations.

## âš ï¸ Limitations

- Predictions are estimates, not guaranteed delivery outcomes.
- Model scores are not calibrated probabilities.
- Performance depends on the quality and distribution of the training data.
- Feature importance indicates model reliance, not causation.
- The model uses selected shipment features and may not capture every factor affecting delivery.
- Reported evaluation metrics are notebook results and have not been independently recomputed from the deployed model artifact.

## ðŸ”® Future Improvements

- Validate the model using a chronological or newer holdout dataset.
- Improve recall for late-delivery cases.
- Calibrate model scores before interpreting them as probabilities.
- Explore additional shipment and operational features.
- Monitor model performance as new shipment data becomes available.
- Improve model explainability and prediction-level insights.

---

## ðŸ‘¨â€ðŸ’» Author

**Anmol Singh Parihar**

- GitHub: [@anmolsinghparihar](https://github.com/anmolsinghparihar)
- Project Repository: [LogiCast](https://github.com/anmolsinghparihar/LogiCast)
- Live Application: [logicast.streamlit.app](https://logicast.streamlit.app/)

---

\<p align="center">   If you find this project useful, consider giving the repository a â­ \</p>
