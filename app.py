import streamlit as st
import pandas as pd
import joblib

# Load Saved Files
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")

st.title("🩺 Diabetes Prediction System")

st.write("Enter the patient details below and click Predict.")

Pregnancies = st.number_input("Pregnancies", min_value=0, value=1)

Glucose = st.number_input("Glucose", min_value=0, value=120)

BloodPressure = st.number_input("Blood Pressure", min_value=0, value=70)

SkinThickness = st.number_input("Skin Thickness", min_value=0, value=20)

Insulin = st.number_input("Insulin", min_value=0, value=80)

BMI = st.number_input("BMI", min_value=0.0, value=25.0)

DiabetesPedigreeFunction = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    value=0.50,
    format="%.3f"
)

Age = st.number_input("Age", min_value=1, value=30)

if st.button("Predict"):

    data = pd.DataFrame([{
        "Pregnancies": Pregnancies,
        "Glucose": Glucose,
        "BloodPressure": BloodPressure,
        "SkinThickness": SkinThickness,
        "Insulin": Insulin,
        "BMI": BMI,
        "DiabetesPedigreeFunction": DiabetesPedigreeFunction,
        "Age": Age
    }])

    data = data[columns]

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("Prediction: Person is likely to have Diabetes.")
    else:
        st.success("Prediction: Person is not likely to have Diabetes.")