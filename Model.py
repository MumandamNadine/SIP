import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from datetime import datetime
from pathlib import Path
import time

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
# Live Data Simulation
# -------------------------------
def get_live_data():
    production = np.random.randint(80, 150)  # MWh
    consumption = np.random.randint(60, 140) # MWh
    co2_saved = round((production - consumption) * 0.8, 2)  # tons
    return production, consumption, co2_saved

if "history" not in st.session_state:
    st.session_state["history"] = pd.DataFrame(
        columns=["Timestamp", "Production (MWh)", "Consumption (MWh)", "CO₂ Saved (tons)"]
    )

# -------------------------------
# App Tabs
# -------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📡 Live Plant Data", "📊 Asset Dashboard", "🔮 Simulator", "📑 Sustainability Report"
])

# -------------------------------
# Tab 1: Live Plant Data
# -------------------------------
with tab1:
    st.header("📡 Live Plant Data Dashboard")
    prod, cons, co2 = get_live_data()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    new_row = {"Timestamp": timestamp, "Production (MWh)": prod,
               "Consumption (MWh)": cons, "CO₂ Saved (tons)": co2}
    st.session_state["history"] = pd.concat(
        [st.session_state["history"], pd.DataFrame([new_row])],
        ignore_index=True
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Energy Production", f"{prod} MWh")
    col2.metric("Consumption", f"{cons} MWh")
    col3.metric("CO₂ Saved", f"{co2} tons")
    col4.metric("Last Updated", timestamp)

    st.subheader("📊 Production vs Consumption")
    st.line_chart(st.session_state["history"][["Production (MWh)", "Consumption (MWh)"]])

    st.subheader("📑 Historical Data Table")
    st.dataframe(st.session_state["history"].sort_values(by="Timestamp", ascending=False))

# -------------------------------
# Tab 2: Asset Dashboard
# -------------------------------
with tab2:
    st.header("📊 Energy Asset Dashboard")
    choice = st.selectbox("Select an energy asset:", list(asset_defaults.keys()))
    data = asset_defaults[choice]

    col1, col2, col3 = st.columns(3)
    col1.metric("⚡ Energy Output (kWh)", data["energy"])
    col2.metric("🌱 CO₂ Emissions (kg)", data["co2"])
    col3.metric("⚙️ Efficiency (%)", data["eff"])

    df_chart = pd.DataFrame.from_dict(asset_defaults, orient="index").reset_index().rename(columns={"index": "Asset"})
    fig = px.bar(df_chart, x="Asset", y="co2", color="Asset", title="CO₂ Emissions by Energy Asset (kg)", text="co2")
    st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# Tab 3: Simulator
# -------------------------------
with tab3:
    st.header("🔮 Future Scenario Simulator")
    fuel_mass = st.slider("Fuel Mass (tonnes)", 10, 1000, 200)
    load_factor = st.slider("Load Factor (%)", 10, 100, 70)
    ambient_temp = st.slider("Ambient Temp (°C)", -20, 50, 20)

    features = pd.DataFrame([{
        "fuel_mass_tonnes": fuel_mass,
        "load_factor_pct": load_factor,
        "ambient_temp_C": ambient_temp
    }])

    if eff_model:
        pred_eff = eff_model.predict(features)[0] * 100
    else:
        pred_eff = max(20, min(90, (0.8 * load_factor) - (0.1 * abs(ambient_temp - 20))))

    if co2_model:
        pred_co2 = co2_model.predict(features)[0]
    else:
        pred_co2 = fuel_mass * (load_factor / 100) * 0.8

    col1, col2 = st.columns(2)
    col1.metric("Predicted Efficiency (%)", f"{pred_eff:.2f}")
    col2.metric("Predicted CO₂ Intensity (kg/kWh)", f"{pred_co2:.2f}")

    st.info(f"📌 Insight: Increasing efficiency above 70% could save ~{pred_co2*0.3:.1f} kg CO₂ daily.")

# -------------------------------
# Tab 4: Sustainability Report
# -------------------------------
with tab4:
    st.header("📑 Sustainability Reporting")
    st.write("This section aggregates KPIs and provides compliance-ready reporting.")

    summary = {
        "Total Records": len(st.session_state["history"]),
        "Average Production (MWh)": st.session_state["history"]["Production (MWh)"].mean(),
        "Average Consumption (MWh)": st.session_state["history"]["Consumption (MWh)"].mean(),
        "Total CO₂ Saved (tons)": st.session_state["history"]["CO₂ Saved (tons)"].sum()
    }
    st.json(summary)

    st.download_button("⬇️ Download Report (CSV)", st.session_state["history"].to_csv(index=False), "sustainability_report.csv")
