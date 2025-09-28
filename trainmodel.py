# ---------------------------
# Imports
# ---------------------------
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ---------------------------
# Constants
# ---------------------------
SHEET_NAME = "Random Dataset"   # your Excel sheet name
DEFAULT_EFS = {"Default": 3000} # example emission factor (kg CO2 per tonne)
DEFAULT_OUTPUT_DIR = Path("./outputs")
REQUIRED_FEATURES = ["fuel_mass_tonnes", "load_factor_pct", "ambient_temp_C"]

# Change this to the path of your dataset
DATASET_PATH = Path(r"C:\Users\KIIT\Downloads\Dataset.xlsx")

# ---------------------------
# Functions
# ---------------------------

def load_data(excel_path: Path, sheet: str = SHEET_NAME) -> pd.DataFrame:
    if not excel_path.exists():
        raise FileNotFoundError(f"Input file not found: {excel_path}")
    return pd.read_excel(excel_path, sheet_name=sheet)


def compute_metrics(df: pd.DataFrame, efs: dict = DEFAULT_EFS) -> pd.DataFrame:
    df = df.copy()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Fuel energy in MJ
    df["fuel_energy_input_MJ"] = df["fuel_mass_tonnes"] * 1000.0 * df["fuel_LHV_MJ_per_kg"]

    # Useful energy MJ
    df["electricity_MWh"] = df.get("electricity_MWh", 0).fillna(0)
    df["heat_MWh"] = df.get("heat_MWh", 0).fillna(0)
    df["useful_energy_MJ"] = (df["electricity_MWh"] + df["heat_MWh"]) * 3600.0

    # Efficiency
    df["efficiency_ratio"] = df.apply(
        lambda r: (r["useful_energy_MJ"] / r["fuel_energy_input_MJ"])
        if (pd.notna(r["useful_energy_MJ"]) and pd.notna(r["fuel_energy_input_MJ"]) and r["fuel_energy_input_MJ"] > 0)
        else np.nan,
        axis=1,
    )
    df["efficiency_pct"] = df["efficiency_ratio"] * 100.0

    # CO2 estimate
    def estimate_co2(row):
        if pd.notna(row.get("cems_CO2_kg")):
            return row["cems_CO2_kg"]
        ft = row.get("fuel_type", "Default")
        ef = efs.get(ft, efs.get("Default"))
        mass = row.get("fuel_mass_tonnes", 0) or 0
        return mass * ef

    df["CO2_kg"] = df.apply(estimate_co2, axis=1)

    # CO2 intensity
    df["useful_energy_kWh"] = df["useful_energy_MJ"] / 3.6
    df["CO2_intensity_kg_per_kWh"] = df.apply(
        lambda r: (r["CO2_kg"] / r["useful_energy_kWh"])
        if (pd.notna(r["useful_energy_kWh"]) and r["useful_energy_kWh"] > 0)
        else np.nan,
        axis=1,
    )

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def train_rf_regressor(X, y, random_state=42):
    model = RandomForestRegressor(n_estimators=200, random_state=random_state)
    model.fit(X, y)
    return model


def train_and_evaluate(df: pd.DataFrame, features: list, target: str, output_dir: Path, model_name: str):
    df_clean = df.dropna(subset=features + [target]).copy()
    if df_clean.shape[0] < 5:
        return None, {"error": "Not enough rows to train"}, None

    X = df_clean[features].astype(float).values
    y = df_clean[target].astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = train_rf_regressor(X_train, y_train, random_state=42)
    y_pred = model.predict(X_test)

    results = {
        "n_rows": df_clean.shape[0],
        "rmse": float(mean_squared_error(y_test, y_pred, squared=False)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
    }

    # Ensure output dir exists
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{model_name}.joblib"
    joblib.dump(model, model_path)

    return model, results, str(model_path)


def predict_from_model(model, df_features):
    return model.predict(df_features.values)


# ---------------------------
# Main Script
# ---------------------------

# Load dataset
df_raw = load_data(DATASET_PATH, sheet=SHEET_NAME)
print("Raw rows:", len(df_raw))

# Compute metrics
df = compute_metrics(df_raw, efs=DEFAULT_EFS)

# Display all columns and rows
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)

# Train Efficiency Model
df["target_efficiency"] = df["efficiency_ratio"]
eff_model, eff_results, eff_model_path = train_and_evaluate(
    df, REQUIRED_FEATURES, "target_efficiency", DEFAULT_OUTPUT_DIR, "rf_efficiency"
)
print("Efficiency model results:", eff_results)

# Train CO2 Intensity Model
df["target_co2_intensity"] = df["CO2_intensity_kg_per_kWh"]
co2_model, co2_results, co2_model_path = train_and_evaluate(
    df, REQUIRED_FEATURES, "target_co2_intensity", DEFAULT_OUTPUT_DIR, "rf_co2_intensity"
)
print("CO2 intensity model results:", co2_results)

# Predict for all rows
if eff_model is not None:
    df['predicted_efficiency_ratio'] = predict_from_model(eff_model, df[REQUIRED_FEATURES])
    df['predicted_efficiency_pct'] = df['predicted_efficiency_ratio'] * 100

if co2_model is not None:
    df['predicted_CO2_intensity_kg_per_kWh'] = predict_from_model(co2_model, df[REQUIRED_FEATURES])

# Show a dashboard table
columns_to_show = [
    'timestamp', 'plant_id', 'fuel_mass_tonnes', 'load_factor_pct', 'ambient_temp_C',
    'electricity_MWh', 'heat_MWh', 'fuel_energy_input_MJ', 'useful_energy_MJ',
    'efficiency_ratio', 'efficiency_pct', 'predicted_efficiency_ratio', 'predicted_efficiency_pct',
    'CO2_kg', 'CO2_intensity_kg_per_kWh', 'predicted_CO2_intensity_kg_per_kWh'
]

dashboard_table = df[columns_to_show]
dashboard_table