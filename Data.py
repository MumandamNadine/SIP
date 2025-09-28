import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------
# Config
# -------------------------------
EFF_MODEL_PATH = Path("./outputs/rf_efficiency.joblib")
CO2_MODEL_PATH = Path("./outputs/rf_co2_intensity.joblib")

# -------------------------------
# Load models safely
# -------------------------------
def load_model(path):
    try:
        return joblib.load(path)
    except:
        return None

eff_model = load_model(EFF_MODEL_PATH)
co2_model = load_model(CO2_MODEL_PATH)

# -------------------------------
# UI Setup
# -------------------------------
st.set_page_config(page_title="Sustainability Digital Twin", layout="wide")

st.title("🌍 Sustainability Digital Twin")
st.markdown("Click an **energy asset** to view performance, emissions, and predictions.")

# Energy options
assets = ["🏠 Homes (Consumer Demand)", "🌬 Wind Turbine", "☀️ Solar Panel", "🔥 Fuel Plant", "🌱 Biogas Plant"]
choice = st.radio("Select an energy source:", assets, horizontal=True)

# -------------------------------
# Asset Metrics (Example defaults)
# -------------------------------
asset_defaults = {
    "🏠 Homes (Consumer Demand)": {"energy": 50, "co2": 0, "eff": 90},
    "🌬 Wind Turbine": {"energy": 300, "co2": 5, "eff": 80},
    "☀️ Solar Panel": {"energy": 200, "co2": 2, "eff": 85},
    "🔥 Fuel Plant": {"energy": 500, "co2": 800, "eff": 45},
    "🌱 Biogas Plant": {"energy": 250, "co2": 150, "eff": 65},
}

data = asset_defaults[choice]

st.subheader(f"⚡ Current Performance: {choice}")
col1, col2, col3 = st.columns(3)
col1.metric("Energy Output (kWh)", data["energy"])
col2.metric("CO₂ Emissions (kg)", data["co2"])
col3.metric("Efficiency (%)", data["eff"])

# -------------------------------
# User Prediction Simulator
# -------------------------------
st.subheader("🔮 Simulate Future Scenario")

fuel_mass = st.slider("Fuel Mass (tonnes)", 10, 1000, 200)
load_factor = st.slider("Load Factor (%)", 10, 100, 70)
ambient_temp = st.slider("Ambient Temp (°C)", -20, 50, 20)

features = pd.DataFrame([{
    "fuel_mass_tonnes": fuel_mass,
    "load_factor_pct": load_factor,
    "ambient_temp_C": ambient_temp
}])

# -------------------------------
# Prediction logic
# -------------------------------
if eff_model:
    pred_eff = eff_model.predict(features)[0] * 100
else:
    # fallback estimation: efficiency drops if load is too high, or temp too extreme
    pred_eff = max(20, min(90, (0.8 * load_factor) - (0.1 * abs(ambient_temp - 20))))

if co2_model:
    pred_co2 = co2_model.predict(features)[0]
else:
    # fallback estimation: CO₂ grows with fuel mass and load factor
    pred_co2 = fuel_mass * (load_factor / 100) * 0.8

# -------------------------------
# Show predictions
# -------------------------------
st.write("### Predicted Results")
col1, col2 = st.columns(2)

with col1:
    if pred_eff < 50:
        st.error(f"Predicted Efficiency: {pred_eff:.2f}% ❌ Low")
    else:
        st.success(f"Predicted Efficiency: {pred_eff:.2f}% ✅ Good")

with col2:
    if pred_co2 > 400:
        st.error(f"Predicted CO₂ Intensity: {pred_co2:.2f} kg/kWh ❌ High")
    else:
        st.success(f"Predicted CO₂ Intensity: {pred_co2:.2f} kg/kWh ✅ Low")
