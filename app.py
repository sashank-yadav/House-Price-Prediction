import streamlit as st
import joblib
import pandas as pd

# -------------------------
# Load Model
# -------------------------
model = joblib.load("models/model.pkl")

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Enter the house details below and click Predict.")

st.divider()

# -------------------------
# User Inputs
# -------------------------

medinc = st.number_input(
    "Median Income",
    min_value=0.0,
    value=5.0,
    step=0.1
)

houseage = st.number_input(
    "House Age",
    min_value=1,
    value=20
)

averooms = st.number_input(
    "Average Rooms",
    min_value=1.0,
    value=5.0,
    step=0.1
)

avebedrms = st.number_input(
    "Average Bedrooms",
    min_value=1.0,
    value=1.0,
    step=0.1
)

population = st.number_input(
    "Population",
    min_value=1,
    value=500
)

aveoccup = st.number_input(
    "Average Occupancy",
    min_value=1.0,
    value=3.0,
    step=0.1
)

latitude = st.number_input(
    "Latitude",
    value=37.88
)

longitude = st.number_input(
    "Longitude",
    value=-122.23
)

# -------------------------
# Prediction
# -------------------------

if st.button("Predict House Price"):

    input_data = pd.DataFrame([[
        medinc,
        houseage,
        averooms,
        avebedrms,
        population,
        aveoccup,
        latitude,
        longitude
    ]], columns=[
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude"
    ])

    prediction = model.predict(input_data)

    st.success(f"Predicted House Value: ${prediction[0]*100000:.2f}")