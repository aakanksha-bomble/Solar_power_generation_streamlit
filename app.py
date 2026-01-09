# -*- coding: utf-8 -*-


import streamlit as st
import pickle
import numpy as np

# Load trained model
model = pickle.load(open("xgb_model.pkl", "rb"))

st.set_page_config(
    page_title="Solar Power Prediction",
    layout="centered"
)

st.title("☀️ Solar Power Prediction Model")
st.write("Enter weather features to predict solar power generated")

# -----------------------------
# Input Layout
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    month = st.number_input("Month", min_value=1, max_value=12, step=1)
    first_hour = st.number_input("First Hour of Period", min_value=0, max_value=23, step=1)
    is_daylight = st.checkbox("Is Daylight")
    distance_solar_noon = st.number_input("Distance to Solar Noon")
    avg_temp_day = st.number_input("Average Temperature (Day)")
    avg_wind_dir_day = st.number_input("Average Wind Direction (Day)")

with col2:
    avg_wind_speed_day = st.number_input("Average Wind Speed (Day)")
    sky_cover = st.number_input("Sky Cover")
    visibility = st.number_input("Visibility")
    rel_humidity = st.number_input("Relative Humidity")
    avg_wind_speed_period = st.number_input("Average Wind Speed (Period)")
    avg_bar_press_period = st.number_input("Average Barometric Pressure (Period)")

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Solar Power"):
    X = np.array([[
        month,
        first_hour,
        is_daylight,
        distance_solar_noon,
        avg_temp_day,
        avg_wind_dir_day,
        avg_wind_speed_day,
        sky_cover,
        visibility,
        rel_humidity,
        avg_wind_speed_period,
        avg_bar_press_period
    ]], dtype=object)

    y_pred = model.predict(X)[0]
    y_pred = max(0, float(y_pred))

    st.success(f"⚡ Predicted Solar Power Output: **{round(y_pred, 3)}**")
