import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle
import time


# -----------------------------
# Load model and preprocessors (only once per session)
# -----------------------------
@st.cache_resource
def load_artifacts():
    with st.spinner("🔄 Loading model and preprocessing objects..."):
        model = load_model("notebooks/model.h5")

        with open("notebooks/label_encoder.pkl", "rb") as file:
            label_encoder = pickle.load(file)

        with open("notebooks/onehot_encoder.pkl", "rb") as file:
            onehot_encoder = pickle.load(file)

        with open("notebooks/scaler.pkl", "rb") as file:
            scaler = pickle.load(file)

        time.sleep(1)  # just to show spinner
    return model, label_encoder, onehot_encoder, scaler


model, label_encoder, onehot_encoder, scaler = load_artifacts()


# -----------------------------
# Helper: Preprocess input
# -----------------------------
def preprocess_input(input_data, label_encoder, onehot_encoder, scaler):
    # One-hot encode Geography
    onehot_encoded = onehot_encoder.transform([[input_data["Geography"]]]).toarray()
    columns = onehot_encoder.get_feature_names_out(["Geography"])
    onehot_encoded_df = pd.DataFrame(onehot_encoded, columns=columns)

    # Combine input
    input_df = pd.DataFrame([input_data])
    input_df = pd.concat([input_df.reset_index(drop=True), onehot_encoded_df], axis=1)
    input_df.drop("Geography", axis=1, inplace=True)

    # Encode Gender
    input_df["Gender"] = label_encoder.transform(input_df["Gender"])

    # Scale
    input_scaled = scaler.transform(input_df)
    return input_scaled


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Bank Churn Prediction", layout="wide")

st.title("🏦 Bank Customer Churn Prediction Using ANN")
st.write("Provide customer details below to check churn probability.")

# Split layout for responsiveness
col1, col2 = st.columns(2)

with col1:
    creditscore = st.number_input(
        "Credit Score", min_value=300, max_value=850, value=650
    )
    gender = st.selectbox("Gender", label_encoder.classes_)
    age = st.number_input("Age", min_value=18, max_value=92, value=30)
    tenure = st.slider("Tenure (Years with Bank)", min_value=0, max_value=10, value=5)
    num_of_products = st.selectbox("Number of Products", [1, 2, 3, 4])

with col2:
    geography = st.selectbox("Geography", onehot_encoder.categories_[0])
    balance = st.number_input("Balance", min_value=0.0, value=50000.0, step=1000.0)
    has_cr_card = st.selectbox("Has Credit Card?", [0, 1])  # 0 = No, 1 = Yes
    is_active_member = st.selectbox("Is Active Member?", [0, 1])  # 0 = No, 1 = Yes
    estimated_salary = st.number_input(
        "Estimated Salary", min_value=0.0, value=50000.0, step=1000.0
    )

# Collect input
input_data = {
    "CreditScore": creditscore,
    "Geography": geography,
    "Gender": gender,
    "Age": age,
    "Tenure": tenure,
    "Balance": balance,
    "NumOfProducts": num_of_products,
    "HasCrCard": has_cr_card,
    "IsActiveMember": is_active_member,
    "EstimatedSalary": estimated_salary,
}

st.markdown("---")

# Prediction button
if st.button("🔮 Predict Churn", use_container_width=True):
    with st.spinner("Analyzing customer profile..."):
        input_scaled = preprocess_input(
            input_data, label_encoder, onehot_encoder, scaler
        )
        prob = model.predict(input_scaled)[0][0]
        time.sleep(1)  # just to show spinner

    # Display result
    if prob > 0.5:
        st.error(f"❌ Customer is likely to churn (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Customer is likely to stay (Probability: {1 - prob:.2f})")
