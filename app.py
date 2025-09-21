import streamlit as st
import numpy as np
import pickle

# Load the trained model
with open("insurance_xgb_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("🏥 Medical Insurance Cost Prediction")
st.write("Predict medical insurance costs based on personal information")

# Input fields
age = st.number_input("Age", min_value=18, max_value=100, value=30)
sex = st.selectbox("Sex", ("Male", "Female"))
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
children = st.number_input("Number of Children", min_value=0, max_value=5, value=0)
smoker = st.selectbox("Smoker", ("Yes", "No"))
region = st.selectbox("Region", ("Southeast", "Southwest", "Northeast", "Northwest"))

# Encoding inputs (same as training)
sex = 0 if sex == "Male" else 1
smoker = 0 if smoker == "Yes" else 1
region_dict = {"Southeast": 0, "Southwest": 1, "Northeast": 2, "Northwest": 3}
region = region_dict[region]

# Prediction button
if st.button("Predict Insurance Cost"):
    input_data = np.array([[age, sex, bmi, children, smoker, region]])
    prediction = model.predict(input_data)
    st.success(f"💰 Estimated Insurance Cost: USD {prediction[0]:,.2f}")
