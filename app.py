import streamlit as st
import pickle
import numpy as np

st.title("🏦 Loan Approval Prediction")

try:
    model = pickle.load(open("loan_model.pkl", "rb"))
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
income = st.number_input("Applicant Income", min_value=0)
loan = st.number_input("Loan Amount", min_value=0)
credit = st.selectbox("Credit History", [0, 1])

gender = 1 if gender == "Male" else 0
married = 1 if married == "Yes" else 0

if st.button("Predict"):
    features = np.array([[gender, married, income, loan, credit]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")