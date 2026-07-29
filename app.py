import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Forest Fire Prediction",
    page_icon="🔥",
    layout="wide"
)

st.title("🔥 AI Based Forest Fire Prediction System")
st.write("Enter environmental details to predict the possibility of a forest fire.")

# -----------------------------
# Load Files
# -----------------------------
try:
    model = joblib.load("forest_fire_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

st.success("✅ Model Loaded Successfully")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Input Parameters")

temperature = st.sidebar.slider(
    "Temperature (°C)",
    0.0,
    60.0,
    30.0
)

humidity = st.sidebar.slider(
    "Humidity (%)",
    0.0,
    100.0,
    50.0
)

wind_speed = st.sidebar.slider(
    "Wind Speed (km/h)",
    0.0,
    100.0,
    10.0
)

rainfall = st.sidebar.slider(
    "Rainfall (mm)",
    0.0,
    300.0,
    0.0
)

pressure = st.sidebar.slider(
    "Pressure (hPa)",
    900.0,
    1100.0,
    1013.0
)

soil_moisture = st.sidebar.slider(
    "Soil Moisture (%)",
    0.0,
    100.0,
    40.0
)

vegetation_density = st.sidebar.slider(
    "Vegetation Density (%)",
    0.0,
    100.0,
    50.0
)

ndvi = st.sidebar.slider(
    "NDVI",
    -1.0,
    1.0,
    0.5
)

if st.button("Predict Fire"):
        # Create empty dataframe with training columns
    input_df = pd.DataFrame(
        np.zeros((1, len(feature_columns))),
        columns=feature_columns
    )

    # Fill numerical values
    numerical_values = {
        "Temperature (°C)": temperature,
        "Humidity (%)": humidity,
        "Wind Speed (km/h)": wind_speed,
        "Rainfall (mm)": rainfall,
        "Pressure (hPa)": pressure,
        "Soil Moisture (%)": soil_moisture,
        "Vegetation Density (%)": vegetation_density,
        "NDVI": ndvi,
    }

    for col, value in numerical_values.items():
        if col in input_df.columns:
            input_df[col] = value

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    # Probability (if supported)
    probability = None
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("🔥 Forest Fire Detected")
    else:
        st.success("✅ No Forest Fire Detected")

    if probability is not None:
        st.write(f"Fire Probability: **{probability*100:.2f}%**")