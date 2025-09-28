import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# -------------------------------
# Config
# -------------------------------
st.set_page_config(page_title="🌍 Sustainability Digital Twin", layout="wide")

EFF_MODEL_PATH = Path("models/rf_efficiency.joblib")
CO2_MODEL_PATH = Path("models/rf_co2_intensity.joblib")

# Load models
def load_model(path):
    try:
        return joblib.load(path)
    except:
        return None

eff_model = load_model(EFF_MODEL_PATH)
co2_model = load_model(CO2_MODEL_PATH)

# -------------------------------
# Default asset data
# -------------------------------
asset_defaults = {
    "🏠 Homes": {"energy": 50, "co2": 0, "eff": 90},
    "🌬 Wind Turbine": {"energy": 300, "co2": 5, "eff": 80},
    "☀️ Solar Panel": {"energy": 200, "co2": 2, "eff": 85},
    "🔥 Fuel Plant": {"energy": 500, "co2": 800, "eff": 45},
    "🌱 Biogas Plant": {"energy": 250, "co2": 150, "eff": 65},
}

# -------------------------------
# Efficiency Badge (color-coded)
# -------------------------------
def efficiency_badge(value):
    if value < 50:
        color = "red"
        label = "🔴 Low"
    elif value < 75:
        color = "orange"
        label = "🟠 Medium"
    else:
        color = "green"
        label = "🟢 High"
    return f"<span style='color:{color}; font-weight:bold;'>{value:.1f}% ({label})</span>"

# -------------------------------
# Session storage
# -------------------------------
if "history" not in st.session_state:
    st.session_state["history"] = pd.DataFrame(
        columns=["Asset", "Fuel Mass (t)", "Load Factor (%)", "Temp (°C)", "Efficiency (%)", "CO₂ Intensity (kg/kWh)"]
    )

# -------------------------------
# App Tabs
# -------------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Asset Dashboard", "🔮 Simulator", "📑 Sustainability Report"
])

# -------------------------------
# Tab 1: Asset Dashboard
# -------------------------------
with tab1:
    st.header("📊 Energy Asset Dashboard")
    choice = st.selectbox("Select an energy asset:", list(asset_defaults.keys()))
    data = asset_defaults[choice]

    col1, col2, col3 = st.columns(3)
    col1.metric("⚡ Energy Output (kWh)", data["energy"])
    col2.metric("🌱 CO₂ Emissions (kg)", data["co2"])
    col3.markdown("**⚙️ Efficiency**")
    col3.markdown(efficiency_badge(data["eff"]), unsafe_allow_html=True)

    df_chart = pd.DataFrame.from_dict(asset_defaults, orient="index").reset_index().rename(columns={"index": "Asset"})
    fig = px.bar(df_chart, x="Asset", y="co2", color="Asset", title="CO₂ Emissions by Energy Asset (kg)", text="co2")
    st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# Tab 2: Simulator
# -------------------------------
with tab2:
    st.header("🔮 Future Scenario Simulator")
    sim_choice = st.selectbox("Select asset to simulate:", list(asset_defaults.keys()))

    if sim_choice in ["🔥 Fuel Plant", "🌱 Biogas Plant"]:
        st.subheader(f"Simulation for {sim_choice}")
        fuel_mass = st.slider("Fuel Mass (tonnes)", 10, 1000, 200)
        load_factor = st.slider("Load Factor (%)", 10, 100, 70)
        ambient_temp = st.slider("Ambient Temp (°C)", -20, 50, 20)

        features = pd.DataFrame([{
            "fuel_mass_tonnes": fuel_mass,
            "load_factor_pct": load_factor,
            "ambient_temp_C": ambient_temp
        }])

        pred_eff = eff_model.predict(features)[0] * 100 if eff_model else max(20, min(90, (0.8 * load_factor) - (0.1 * abs(ambient_temp - 20))))
        pred_co2 = co2_model.predict(features)[0] if co2_model else fuel_mass * (load_factor / 100) * 0.8

        col1, col2 = st.columns(2)
        col1.markdown("**Predicted Efficiency**")
        col1.markdown(efficiency_badge(pred_eff), unsafe_allow_html=True)
        col2.metric("Predicted CO₂ Intensity (kg/kWh)", f"{pred_co2:.2f}")

        st.info(f"📌 Insight: Increasing efficiency above 70% could save ~{pred_co2*0.3:.1f} kg CO₂ daily.")

        # Save to history
        new_row = {
            "Asset": sim_choice,
            "Fuel Mass (t)": fuel_mass,
            "Load Factor (%)": load_factor,
            "Temp (°C)": ambient_temp,
            "Efficiency (%)": pred_eff,
            "CO₂ Intensity (kg/kWh)": pred_co2
        }
        st.session_state["history"] = pd.concat(
            [st.session_state["history"], pd.DataFrame([new_row])],
            ignore_index=True
        )

    elif sim_choice == "☀️ Solar Panel":
        st.subheader("Simulation for Solar Panel")
        sunlight_hours = st.slider("Daily Sunlight Hours", 0, 12, 6)
        pred_eff = 15 + (sunlight_hours * 2)
        st.metric("Estimated Efficiency (%)", f"{min(pred_eff,100):.2f}")

    elif sim_choice == "🌬 Wind Turbine":
        st.subheader("Simulation for Wind Turbine")
        wind_speed = st.slider("Wind Speed (m/s)", 0, 25, 10)
        pred_eff = min(100, wind_speed * 4)
        st.metric("Estimated Efficiency (%)", f"{pred_eff:.2f}")

    elif sim_choice == "🏠 Homes":
        st.subheader("Simulation for Homes")
        households = st.slider("Number of Households", 1, 500, 50)
        avg_consumption = households * 30  # kWh/day
        st.metric("Estimated Energy Demand (kWh/day)", f"{avg_consumption}")

# -------------------------------
# Tab 3: Sustainability Report
# -------------------------------
with tab3:
    st.header("📑 Sustainability Reporting")
    st.write("This section aggregates KPIs and provides compliance-ready reporting.")

    if len(st.session_state["history"]) > 0:
        summary = {
            "Total Simulations": len(st.session_state["history"]),
            "Average Efficiency (%)": st.session_state["history"]["Efficiency (%)"].mean(),
            "Average CO₂ Intensity (kg/kWh)": st.session_state["history"]["CO₂ Intensity (kg/kWh)"].mean()
        }
        st.json(summary)

        st.subheader("📊 Simulation History")
        st.dataframe(st.session_state["history"].sort_index(ascending=False))

        st.download_button("⬇️ Download Report (CSV)", st.session_state["history"].to_csv(index=False), "sustainability_report.csv")
    else:
        st.warning("No simulations yet. Run the simulator to generate a report.")
