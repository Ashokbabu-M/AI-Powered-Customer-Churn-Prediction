# AI-Powered Customer Churn Prediction System

An end-to-end machine learning application that predicts customer churn using customer demographic, account, service, and billing information.

## Project Overview

Customer churn occurs when customers discontinue a company's services. Identifying customers who are likely to leave helps businesses develop better customer retention strategies.

This project uses supervised machine learning to estimate customer churn probability and presents predictions through an interactive Streamlit application.

## Key Features

- Customer data preprocessing and exploratory data analysis.
- Logistic Regression and Random Forest model comparison.
- Class imbalance handling using balanced Logistic Regression.
- Model evaluation using Accuracy, Precision, Recall, and F1-score.
- Permutation-based feature importance analysis.
- Interactive Streamlit prediction interface.
- Customer churn probability estimation.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib
- Google Colab

## Machine Learning Approach

The project uses the IBM Telco Customer Churn dataset.

The workflow includes:
1. Data understanding and cleaning.
2. Exploratory data analysis.
3. Feature preparation and encoding.
4. Train-test splitting.
5. Model training and comparison.
6. Evaluation and feature importance analysis.
7. Model saving and prediction.

The final model uses **Balanced Logistic Regression** to give greater importance to identifying customers who may churn.

## Model Evaluation

Results on the held-out test dataset:

| Metric | Logistic Regression | Random Forest | Balanced Logistic Regression |
|---|---:|---:|---:|
| Accuracy | 80.55% | 78.21% | 73.81% |
| Precision | 65.72% | 61.43% | 50.43% |
| Recall | 55.88% | 48.13% | 78.34% |
| F1-score | 60.40% | 53.97% | 61.36% |

Balanced Logistic Regression achieved the highest recall and F1-score among the three evaluated models.

## Dataset

Source: IBM Telco Customer Churn dataset.

[IBM Dataset Repository](https://github.com/IBM/telco-customer-churn-on-icp4d)

The dataset contains 7,043 customer records and 21 columns.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
├── models/
│   └── customer_churn_model.pkl
├── notebooks/
├── reports/
└── src/
```

## Run the Application

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

The saved model must be available at the path expected by the application.

## Important Note

The model produces estimated churn probabilities based on historical data. Predictions are not guarantees of future customer behavior.

## Future Improvements

- Hyperparameter tuning and threshold optimization.
- Model explainability using SHAP.
- Improved customer retention recommendations.
- Additional model validation and monitoring.
- Cloud deployment.

## Author

AI/ML Project – Customer Churn Prediction System

## Application Screenshots

### 1. Customer Information Input Form — Screenshot 1

![Customer Input Screenshot 1](screenshots/1app_input.png)

### 2. Customer Information Input Form — Screenshot 2

![Customer Input Screenshot 2](screenshots/2app_input.png)

### 3. High Churn Probability Prediction

![High Churn Prediction](screenshots/high_churn_prediction.png)

### 4. Low Churn Probability Prediction

![Low Churn Prediction](screenshots/low_churn_prediction.png)

**Live Application:** [Customer Churn Prediction System](https://ai-powered-customer-churn-prediction-namfkknzswkqryrpvnjhxh.streamlit.app/)