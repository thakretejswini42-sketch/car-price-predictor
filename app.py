import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os

# --- SKLEARN VERSION COMPATIBILITY SHIM ---
# This tricks Python into loading older models on newer scikit-learn versions
from sklearn.compose import _column_transformer as _ct
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList:
        pass
    _ct._RemainderColsList = _RemainderColsList
# ------------------------------------------

# Set up reliable folder tracking
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'LinearRegressionModel.pkl')
data_path = os.path.join(BASE_DIR, 'Cleaned_Car_data.csv')

# 1. Load your machine learning model
model = pickle.load(open(model_path, 'rb'))

# 2. Load the dataset for dropdown entries
car_data = pd.read_csv(data_path)

# --- USER INTERFACE ---
st.title("Car Price Predictor")
st.write("Provide the car specifications below to calculate the predicted valuation.")

# Brand Dropdown
companies = sorted(car_data['company'].unique())
selected_company = st.selectbox("Select Company", companies)

# Model Dropdown (dynamically filters based on selected company)
models = sorted(car_data[car_data['company'] == selected_company]['name'].unique())
selected_model = st.selectbox("Select Model", models)

# Year Dropdown
years = sorted(car_data['year'].unique(), reverse=True)
selected_year = st.selectbox("Select Year", years)

# Fuel Dropdown
fuel_types = car_data['fuel_type'].unique()
selected_fuel = st.selectbox("Select Fuel Type", fuel_types)

# Distance Input
kms_driven = st.number_input("Kilometers Driven", min_value=0, value=10000, step=1000)

# --- ENGINE EXECUTION ---
if st.button("Predict Price"):
    # Convert inputs to the DataFrame shape required by your specific model
    input_data = pd.DataFrame(
        [[selected_model, selected_company, selected_year, kms_driven, selected_fuel]],
        columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
    )
    
    # Run the calculator
    prediction = model.predict(input_data)
    st.success(f"The estimated price of this car is: ₹{np.round(prediction[0], 2):,}")