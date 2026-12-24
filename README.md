# AI-Powered Customer Churn Prediction System

An end-to-end Machine Learning project that analyzes customer data, predicts customer churn, compares classification models, and delivers predictions through an interactive Streamlit web application.

**Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit.

**Live Application:** [Launch Customer Churn Prediction App](https://ai-powered-customer-churn-prediction-namfkknzswkqryrpvnjhxh.streamlit.app/)

---

## 1. Project Overview

Customer churn occurs when customers discontinue a company's products or services.

Identifying customers who are likely to leave helps businesses understand customer behavior and develop effective customer retention strategies.

This project implements a supervised machine learning classification pipeline using the IBM Telco Customer Churn dataset. It includes data cleaning, exploratory data analysis, feature preprocessing, model training, evaluation, and feature importance analysis.

The selected Balanced Logistic Regression model is integrated into an interactive Streamlit application to generate customer churn predictions and estimated churn probabilities.

## 2. Project Objectives

- Understand and analyze customer churn data.
- Clean and preprocess real-world customer data.
- Perform Exploratory Data Analysis (EDA).
- Train and compare multiple machine learning classification models.
- Evaluate models using appropriate performance metrics.
- Identify influential features using permutation importance.
- Deploy the selected model through an interactive web application.

## 3. Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** [IBM Telco Customer Churn – GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d)

**Dataset characteristics:**

- 7,043 customer records.
- 21 original columns.
- 19 input features used for model prediction.
- Binary target variable: Churn (Yes/No).
- 11 blank `TotalCharges` values handled during preprocessing.

The dataset contains customer demographic, account, service subscription, and billing information.

The original dataset is not included in this repository. Download it from the IBM source repository.

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Web Application | Streamlit |
| Development Environment | Google Colab, VS Code |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## 5. Machine Learning Workflow

1. Dataset loading and understanding.
2. Data cleaning and handling missing values.
3. Exploratory Data Analysis.
4. Feature preparation and preprocessing.
5. Train-test splitting.
6. Model development and training.
7. Model evaluation and comparison.
8. Feature importance analysis.
9. Final model selection and saving.
10. Model integration into the Streamlit application.

### Models Evaluated

- Logistic Regression
- Random Forest Classifier
- Balanced Logistic Regression (class-weighted)

## 6. Model Evaluation

The models were evaluated using a held-out test dataset.

| Evaluation Metric | Logistic Regression | Random Forest | Balanced Logistic Regression |
|---|---:|---:|---:|
| Accuracy | 80.55% | 78.21% | 73.81% |
| Precision | 65.72% | 61.43% | 50.43% |
| Recall | 55.88% | 48.13% | 78.34% |
| F1-score | 60.40% | 53.97% | 61.36% |

### Final Model Selection

Balanced Logistic Regression was selected as the final model because it achieved the highest recall (78.34%) and F1-score (61.36%) among the three evaluated models.

Higher recall helps identify more customers who may churn, which is useful when prioritizing customer retention efforts.

However, this comes with lower precision and more false-positive predictions. The model selection therefore prioritizes churn detection while acknowledging this trade-off.

#### Confusion Matrix Interpretation

The selected model identified 293 out of 374 actual churn customers in the test dataset, while producing 288 false-positive predictions. This highlights the trade-off between identifying more potential churners and avoiding unnecessary retention interventions.

## 7. Feature Importance Analysis

Permutation Importance was used to examine how individual input features influence the model's predictive performance.

The most influential features in the evaluation were:

1. Tenure
2. Contract
3. Monthly Charges
4. Internet Service

Feature importance indicates model dependence on the evaluation dataset; it does not establish causal relationships with customer churn.

## 8. Streamlit Application

The trained model is integrated into an interactive Streamlit application.

### Application Features

- Customer demographic information input.
- Account and contract information input.
- Internet and phone service details.
- Billing information input.
- Conditional display of internet-dependent service fields.
- Customer churn prediction.
- Estimated churn probability.
- Input validation and prediction disclaimer.

### Live Application

[Open the Customer Churn Prediction Application](https://ai-powered-customer-churn-prediction-namfkknzswkqryrpvnjhxh.streamlit.app/)

## 9. Application Screenshots

### Customer Information Input – Part 1

![Customer Information Input Part 1](screenshots/1app_input.png)

### Customer Information Input – Part 2

![Customer Information Input Part 2](screenshots/2app_input.png)

### High Churn Probability Prediction

![High Churn Prediction](screenshots/high_churn_prediction.png)

### Low Churn Probability Prediction

![Low Churn Prediction](screenshots/low_churn_prediction.png)

## 10. Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── customer_churn_model.pkl
│
├── notebooks/
│   └── Customer_Churn_Prediction.ipynb
│
├── reports/
│   └── EDA visualizations
│
├── screenshots/
│   ├── 1app_input.png
│   ├── 2app_input.png
│   ├── high_churn_prediction.png
│   └── low_churn_prediction.png
│
└── src/
    ├── 01_data_understanding.py
    ├── 02_exploratory_data_analysis.py
    └── 03_data_preprocessing.py
```

The original dataset is maintained separately and excluded from version control.

## 11. Run the Application Locally

### Step 1: Clone the repository

```bash
git clone https://github.com/Ashokbabu-M/AI-Powered-Customer-Churn-Prediction.git
```

### Step 2: Navigate to the project directory

```bash
cd AI-Powered-Customer-Churn-Prediction
```

### Step 3: Create and activate a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

**Note:** Ensure that the trained model is available at:

```text
models/customer_churn_model.pkl
```

## 12. Future Improvements

- Hyperparameter optimization and decision-threshold tuning.
- Probability calibration and further model validation.
- Model explainability using SHAP.
- Improved customer retention recommendations.
- Model monitoring and performance tracking.

## 13. Limitations

- Predictions are based on the patterns present in the IBM Telco dataset.
- Model performance may differ on new customer populations.
- Churn probabilities are estimates, not guarantees of future customer behavior.
- The selected model prioritizes recall, which results in additional false-positive predictions.

## 14. Author

**Ashokbabu M.**

AI/ML Project – Customer Churn Prediction System

[GitHub Profile](https://github.com/Ashokbabu-M)

---

**Project Status:** Machine Learning model developed, integrated into a Streamlit application, and deployed using Streamlit Community Cloud.
