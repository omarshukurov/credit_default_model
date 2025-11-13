import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load('credit_default_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("💳 Credit Default Risk Predictor")
st.markdown("Enter customer details below to predict the risk of default.")

# Input fields
LIMIT_BAL = st.number_input("Credit Limit (LIMIT_BAL)", 10000, 1000000, 200000)
SEX = st.selectbox("Gender (1=Male, 2=Female)", [1, 2])
EDUCATION = st.selectbox("Education (1=Grad School, 2=University, 3=High School, 4=Others)", [1, 2, 3, 4])
MARRIAGE = st.selectbox("Marital Status (1=Married, 2=Single, 3=Others)", [1, 2, 3])
AGE = st.number_input("Age", 18, 100, 35)


# Payment history
st.subheader("📆 Past Payment Behavior")
PAY_0 = st.number_input("PAY_0 (last month)", -2, 8, 0)
PAY_2 = st.number_input("PAY_2", -2, 8, 0)
PAY_3 = st.number_input("PAY_3", -2, 8, 0)
PAY_4 = st.number_input("PAY_4", -2, 8, 0)
PAY_5 = st.number_input("PAY_5", -2, 8, 0)
PAY_6 = st.number_input("PAY_6", -2, 8, 0)

# Billing and payments
st.subheader("💵 Billing and Payment Amounts")
BILL_AMT1 = st.number_input("BILL_AMT1", 0, 1000000, 50000)
BILL_AMT2 = st.number_input("BILL_AMT2", 0, 1000000, 52000)
BILL_AMT3 = st.number_input("BILL_AMT3", 0, 1000000, 48000)
BILL_AMT4 = st.number_input("BILL_AMT4", 0, 1000000, 47000)
BILL_AMT5 = st.number_input("BILL_AMT5", 0, 1000000, 45000)
BILL_AMT6 = st.number_input("BILL_AMT6", 0, 1000000, 43000)

PAY_AMT1 = st.number_input("PAY_AMT1", 0, 500000, 20000)
PAY_AMT2 = st.number_input("PAY_AMT2", 0, 500000, 21000)
PAY_AMT3 = st.number_input("PAY_AMT3", 0, 500000, 19000)
PAY_AMT4 = st.number_input("PAY_AMT4", 0, 500000, 20000)
PAY_AMT5 = st.number_input("PAY_AMT5", 0, 500000, 20000)
PAY_AMT6 = st.number_input("PAY_AMT6", 0, 500000, 18000)

input_data = pd.DataFrame([{
    'LIMIT_BAL': LIMIT_BAL,
    'SEX': SEX,
    'EDUCATION': EDUCATION,
    'MARRIAGE': MARRIAGE,
    'AGE': AGE,
    'PAY_0': PAY_0, 'PAY_2': PAY_2, 'PAY_3': PAY_3, 'PAY_4': PAY_4, 'PAY_5': PAY_5, 'PAY_6': PAY_6,
    'BILL_AMT1': BILL_AMT1, 'BILL_AMT2': BILL_AMT2, 'BILL_AMT3': BILL_AMT3,
    'BILL_AMT4': BILL_AMT4, 'BILL_AMT5': BILL_AMT5, 'BILL_AMT6': BILL_AMT6,
    'PAY_AMT1': PAY_AMT1, 'PAY_AMT2': PAY_AMT2, 'PAY_AMT3': PAY_AMT3,
    'PAY_AMT4': PAY_AMT4, 'PAY_AMT5': PAY_AMT5, 'PAY_AMT6': PAY_AMT6
}])

# drop ID if it exists
if 'ID' in input_data.columns:
    input_data = input_data.drop(columns=['ID'])

# 🧹 Align input columns with what scaler expects
expected_columns = list(scaler.feature_names_in_)

# Add missing columns with zeros
for col in expected_columns:
    if col not in input_data.columns:
        input_data[col] = 0

# Drop extra columns not seen during training
input_data = input_data[expected_columns]

# Scale the input
scaled_input = scaler.transform(input_data)

# Predict
if st.button("Predict Default Risk"):
    pred = model.predict(scaled_input)[0]
    prob = model.predict_proba(scaled_input)[0][1]

    st.markdown("---")
    if pred == 1:
        st.error(f"⚠️ High Risk of Default! Probability: {prob:.2f}")
    else:
        st.success(f"✅ Low Risk of Default. Probability: {prob:.2f}")
