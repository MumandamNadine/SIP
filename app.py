import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime

st.set_page_config(page_title="Live Plant Dashboard", layout="wide")

# --------------------------
# Simulated Live Data Function
# --------------------------
def get_live_data():
    """Simulate energy production and consumption values"""
    production = np.random.randint(80, 150)  # MWh
    consumption = np.random.randint(60, 140) # MWh
    co2_saved = round((production - consumption) * 0.8, 2)  # tons
    return production, consumption, co2_saved

# --------------------------
# Title
# --------------------------
st.title("⚡ Live Plant Data Dashboard")

# Initialize session state for historical data
if "history" not in st.session_state:
    st.session_state["history"] = pd.DataFrame(columns=["Timestamp", "Production (MWh)", "Consumption (MWh)", "CO₂ Saved (tons)"])

# --------------------------
# Live KPIs
# --------------------------
prod, cons, co2 = get_live_data()
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Add to history
new_row = {"Timestamp": timestamp, "Production (MWh)": prod, "Consumption (MWh)": cons, "CO₂ Saved (tons)": co2}
st.session_state["history"] = pd.concat([st.session_state["history"], pd.DataFrame([new_row])], ignore_index=True)

# KPIs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Energy Production", f"{prod} MWh")
col2.metric("Consumption", f"{cons} MWh")
col3.metric("CO₂ Saved", f"{co2} tons")
col4.metric("Last Updated", timestamp)

# --------------------------
# Chart: Production vs Consumption
# --------------------------
st.subheader("📊 Production vs Consumption")
st.line_chart(st.session_state["history"][["Production (MWh)", "Consumption (MWh)"]])

# --------------------------
# Historical Data Table
# --------------------------
st.subheader("📑 Historical Data Table")
st.dataframe(st.session_state["history"].sort_values(by="Timestamp", ascending=False))

# --------------------------
# Auto Refresh
# --------------------------
st.empty()
time.sleep(2)  # simulate refresh delay
st.rerun()
