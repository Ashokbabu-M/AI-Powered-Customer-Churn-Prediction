
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load trained model with error handling
@st.cache_resource
def load_model():
    try:
        return joblib.load("models/customer_churn_model.pkl")

    except FileNotFoundError:
        st.error(
            "Model file not found. Please check the models folder "
            "and ensure customer_churn_model.pkl is available."
        )
        st.stop()

    except Exception:
        st.error(
            "Unable to load the trained model. Please verify the "
            "model file and the required library versions."
        )
        st.stop()


model = load_model()

# Application heading
st.title("AI-Powered Customer Churn Prediction System")
st.write(
    "Predict the likelihood of customer churn using a trained "
    "machine learning model."
)

st.divider()

st.header("Enter Customer Information")

# 1. Personal information
st.subheader("1. Personal Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

with col2:
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])


# 2. Account information
st.subheader("2. Account Information")

col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12,
        step=1
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

with col2:
    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


# 3. Services and subscriptions
st.subheader("3. Services and Subscriptions")

col1, col2 = st.columns(2)

with col1:
    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

with col2:
    if internet_service == "No":
        st.info(
            "Internet-dependent services are automatically set "
            "to 'No internet service'."
        )

# Set internet-dependent feature values
if internet_service == "No":
    online_security = "No internet service"
    online_backup = "No internet service"
    device_protection = "No internet service"
    tech_support = "No internet service"
    streaming_tv = "No internet service"
    streaming_movies = "No internet service"

else:
    col1, col2 = st.columns(2)

    with col1:
        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No"]
        )

    with col2:
        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No"]
        )


# 4. Billing information
st.subheader("4. Billing Information")

col1, col2 = st.columns(2)

with col1:
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=200.0,
        value=65.50,
        step=1.0
    )

with col2:
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=10000.0,
        value=786.0,
        step=1.0
    )

st.caption(
    "Enter realistic customer account details. "
    "Total Charges should reflect the customer's actual billing history."
)

# Billing validation
if tenure == 0 and total_charges > 0:
    st.warning(
        "A customer with 0 months of tenure would normally "
        "have 0 total charges. Please verify the values."
    )

elif total_charges > (monthly_charges * tenure):
    st.warning(
        "Total Charges appear unusually high compared with "
        "Monthly Charges and Tenure. Please verify the values."
    )

# 5. Prediction button
submitted = st.button(
    "Predict Customer Churn",
    use_container_width=True
)


# 6. Prediction
if submitted:

    customer_input = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    # Match the model's expected feature order
    customer_data = pd.DataFrame(
        [customer_input],
        columns=model.feature_names_in_
    )

    # Predict customer churn
    prediction = int(model.predict(customer_data)[0])

    # Get the probability corresponding to the churn class (1)
    churn_class_index = list(model.classes_).index(1)

    churn_probability = float(
        model.predict_proba(customer_data)[0][churn_class_index]
    )

    st.divider()
    st.header("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("Prediction: Customer Likely to Churn")
        else:
            st.success("Prediction: Customer Likely to Stay")

    with col2:
        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    st.progress(churn_probability)

    st.info(
        "This prediction is an estimate generated by the trained "
        "machine learning model. It is not a guarantee of future behavior."
    )
