from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Streamlit Cloud
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import torch
import torch.nn as nn

# -----------------------------------------------------------------------------
# AirCast AI - Streamlit application
# -----------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
MODEL_ARCHIVE = APP_DIR / "AirCastAI_Models.zip"
TIMEZONE = "Asia/Kolkata"
OPENAQ_BASE_URL = "https://api.openaq.org/v3"
OPENAQ_LOCATION_ID = 6956  # Powai, Mumbai - location used during the sensor audit

FEATURES = ["PM2.5", "PM10", "NO2", "CO", "Ozone", "RH", "AT"]
HORIZONS = [1, 3, 6, 12, 24]
SEQUENCE_LENGTH = 24
FRESHNESS_LIMIT_HOURS = 6
MAX_SHORT_GAP_FILL_HOURS = 2
# Reference conditions used only when converting gas volume fractions (ppb/ppm)
# to mass concentrations. OpenAQ does not provide pressure as a model feature.
GAS_REFERENCE_TEMPERATURE_C = 25.0
GAS_REFERENCE_PRESSURE_KPA = 101.325
GAS_CONSTANT_KPA_L_PER_MOL_K = 8.314462618
GAS_MOLECULAR_WEIGHTS = {
    "NO2": 46.0055,
    "CO": 28.0101,
    "Ozone": 47.9982,
}
MODEL_INPUT_UNITS = {
    "PM2.5": "µg/m³",
    "PM10": "µg/m³",
    "NO2": "µg/m³",
    "CO": "mg/m³",
    "Ozone": "µg/m³",
    "RH": "%",
    "AT": "°C",
}
# Maximum PM2.5 value observed in the supplied XKDR historical dataset.
# This is a warning boundary, not a cap on predictions.
XKDR_OBSERVED_PM25_MAX = 749.62
ROBUST_INPUT_WARNING_LIMIT = 6.0

# Sensor IDs were copied from the Powai sensor catalogue returned by the user.
# If OpenAQ changes a sensor ID, the app reports the affected feature as unavailable.
OPENAQ_SENSOR_IDS = {
    "PM2.5": 12235896,
    "PM10": 12235895,
    "NO2": 12235893,
    "CO": 12235891,
    "Ozone": 12235894,
    "RH": 12235897,
    "AT": 12235899,
}

st.set_page_config(
    page_title="AirCast AI | Mumbai Air Quality Forecast",
    page_icon="🌫️",
    layout="wide",
)


# -----------------------------------------------------------------------------
# Model definitions. The final training notebook must export this architecture.
# -----------------------------------------------------------------------------

class MultiHorizonGRU(nn.Module):
    """GRU: 24 hourly rows x 7 features -> 5 PM2.5 forecast horizons."""

    def __init__(
        self,
        input_size: int = 7,
        hidden_size: int = 64,
        num_layers: int = 1,
        fc_size: int = 32,
        dropout: float = 0.2,
        output_size: int = 5,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, fc_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_size, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.gru(x)
        last_output = sequence_output[:, -1, :]
        return self.fc(last_output)


class MultiHorizonMLP(nn.Module):
    """MLP: flattened 24 x 7 input -> 5 PM2.5 forecast horizons."""

    def __init__(
        self,
        input_size: int = 7,
        sequence_length: int = 24,
        hidden1: int = 64,
        hidden2: int = 32,
        dropout: float = 0.1,
        output_size: int = 5,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            # The trained MLP checkpoint was saved with Flatten at index 0.
            # Keeping this layer preserves its original state_dict key names:
            # network.1, network.4 and network.7.
            nn.Flatten(),
            nn.Linear(input_size * sequence_length, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# -----------------------------------------------------------------------------
# General utility functions
# -----------------------------------------------------------------------------

def normalise_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


FEATURE_ALIASES = {
    "PM2.5": {"pm25", "pm2 5", "pm2.5", "pm25ugm3"},
    "PM10": {"pm10"},
    "NO2": {"no2", "nitrogendioxide"},
    "CO": {"co", "carbonmonoxide"},
    "Ozone": {"ozone", "o3"},
    "RH": {"rh", "relativehumidity", "humidity"},
    "AT": {"at", "temperature", "temp", "airtemperature"},
}

NORMALISED_ALIASES = {
    normalise_name(alias): feature
    for feature, aliases in FEATURE_ALIASES.items()
    for alias in aliases
}


def to_ist_index(values: pd.Series) -> pd.DatetimeIndex:
    parsed = pd.to_datetime(values, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert(TIMEZONE)
    else:
        parsed = parsed.dt.tz_localize(
            TIMEZONE, ambiguous="NaT", nonexistent="shift_forward"
        )
    return pd.DatetimeIndex(parsed)


def find_timestamp_column(frame: pd.DataFrame) -> str | None:
    known = {
        "collectedat", "timestamp", "datetime", "datetimeutc",
        "datetimeist", "date_time", "date", "time", "observationtime",
    }
    for column in frame.columns:
        if normalise_name(column) in known:
            return column

    # CSVs exported with the DatetimeIndex often contain an Unnamed: 0 column.
    for column in frame.columns:
        if str(column).lower().startswith("unnamed"):
            parsed = pd.to_datetime(frame[column], errors="coerce")
            if parsed.notna().mean() >= 0.8:
                return column

    # Last resort: test the first column only (avoids mistaking pollutant values
    # for dates in a wide numeric dataset).
    if len(frame.columns):
        first = frame.columns[0]
        parsed = pd.to_datetime(frame[first], errors="coerce")
        if parsed.notna().mean() >= 0.8:
            return first
    return None


def load_xkdr_csv(file_bytes: bytes) -> tuple[pd.DataFrame, str]:
    """Read XKDR wide CSV; also supports a basic timestamp/parameter/value file."""
    raw = pd.read_csv(io.BytesIO(file_bytes))
    if raw.empty:
        raise ValueError("The uploaded CSV is empty.")

    timestamp_col = find_timestamp_column(raw)
    if timestamp_col is None:
        raise ValueError(
            "I could not identify a timestamp column. Expected a column such as "
            "collected_at, timestamp or datetime."
        )

    index = to_ist_index(raw[timestamp_col])
    raw = raw.drop(columns=[timestamp_col]).copy()
    raw.index = index
    raw = raw.loc[raw.index.notna()].copy()

    if raw.empty:
        raise ValueError("No valid timestamps were found in the uploaded CSV.")

    # Support long format if the upload has parameter/pollutant and value columns.
    normalised_cols = {normalise_name(c): c for c in raw.columns}
    parameter_col = next(
        (normalised_cols[k] for k in ["parameter", "pollutant", "feature"] if k in normalised_cols),
        None,
    )
    value_col = next(
        (normalised_cols[k] for k in ["value", "measurement", "concentration"] if k in normalised_cols),
        None,
    )

    if parameter_col is not None and value_col is not None:
        long = raw[[parameter_col, value_col]].copy()
        long["feature"] = long[parameter_col].map(
            lambda x: NORMALISED_ALIASES.get(normalise_name(x))
        )
        long["value"] = pd.to_numeric(long[value_col], errors="coerce")
        long = long.dropna(subset=["feature", "value"])
        if long.empty:
            raise ValueError("The long-format CSV has no recognised model features.")
        wide = long.pivot_table(
            index=long.index,
            columns="feature",
            values="value",
            aggfunc="mean",
        )
    else:
        rename = {}
        for column in raw.columns:
            feature = NORMALISED_ALIASES.get(normalise_name(column))
            if feature:
                rename[column] = feature
        wide = raw.rename(columns=rename)
        wide = wide.loc[:, ~wide.columns.duplicated()]
        keep = [feature for feature in FEATURES if feature in wide.columns]
        wide = wide[keep].copy()

    for feature in FEATURES:
        if feature not in wide.columns:
            wide[feature] = np.nan
        wide[feature] = pd.to_numeric(wide[feature], errors="coerce")

    wide = wide[FEATURES].sort_index()
    # Collapse duplicate timestamps and align to hourly time steps.
    wide = wide.groupby(level=0).mean(numeric_only=True)
    wide = wide.resample("h").mean()

    if wide["PM2.5"].notna().sum() == 0:
        raise ValueError(
            "The uploaded CSV does not contain a recognisable PM2.5 column. "
            "Please upload the XKDR wide-format dataset."
        )

    return wide, f"Loaded {len(wide):,} hourly rows from the uploaded XKDR CSV."


def get_training_medians(model_bundle: dict | None) -> dict[str, float]:
    if model_bundle and model_bundle.get("feature_scaler") is not None:
        scaler = model_bundle["feature_scaler"]
        if hasattr(scaler, "center_") and len(scaler.center_) == len(FEATURES):
            return dict(zip(FEATURES, map(float, scaler.center_)))
    return {feature: np.nan for feature in FEATURES}


def build_window(
    data: pd.DataFrame,
    origin: pd.Timestamp,
    fallback_medians: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build exactly 24 hourly rows and transparently record filled values."""
    origin = pd.Timestamp(origin)
    if origin.tzinfo is None:
        origin = origin.tz_localize(TIMEZONE)
    else:
        origin = origin.tz_convert(TIMEZONE)
    origin = origin.floor("h")

    expected_index = pd.date_range(
        end=origin, periods=SEQUENCE_LENGTH, freq="h", tz=TIMEZONE
    )
    source = data.reindex(expected_index).copy()
    before_missing = source.isna()
    output = source.copy()
    medians = fallback_medians or {}
    audit = []

    for feature in FEATURES:
        original = source[feature]
        # Forward fill uses the most recent known reading; backfill only handles
        # the leading part of a selected historical window.
        filled = original.ffill().bfill()
        fallback_used = False

        if filled.isna().any():
            fallback = medians.get(feature, np.nan)
            if not np.isfinite(fallback):
                fallback = pd.to_numeric(data[feature], errors="coerce").median()
            if not np.isfinite(fallback):
                fallback = 0.0
            filled = filled.fillna(float(fallback))
            fallback_used = True

        output[feature] = filled.astype(float)
        audit.append({
            "Feature": feature,
            "Missing in 24h window": int(before_missing[feature].sum()),
            "Filled values": int(before_missing[feature].sum()),
            "Median/constant fallback used": fallback_used,
        })

    return output[FEATURES], pd.DataFrame(audit)


# -----------------------------------------------------------------------------
# Model loading and inference
# -----------------------------------------------------------------------------

def load_model_from_folder(model_folder: str, expected_type: str) -> tuple[dict | None, str]:
    """Load one of the exported Final_Models/GRU or Final_Models/MLP bundles."""
    folder = Path(model_folder)
    required = [
        folder / "model.pth",
        folder / "feature_scaler.pkl",
        folder / "target_scaler.pkl",
        folder / "metadata.json",
    ]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        return None, f"{expected_type}: missing files: {', '.join(missing)}"

    try:
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        metadata_type = str(metadata.get("architecture", expected_type)).lower()
        if metadata_type != expected_type.lower():
            raise ValueError(
                f"Folder is {expected_type}, but metadata architecture says {metadata_type}."
            )

        selected_features = metadata.get("selected_features", metadata.get("features", FEATURES))
        if list(selected_features) != FEATURES:
            raise ValueError(
                f"Model feature order does not match the app. Found: {selected_features}"
            )
        if list(metadata.get("horizons", HORIZONS)) != HORIZONS:
            raise ValueError("Model horizons must be [1, 3, 6, 12, 24].")
        if int(metadata.get("sequence_length", SEQUENCE_LENGTH)) != SEQUENCE_LENGTH:
            raise ValueError("Model sequence length must be 24 hours.")
        if int(metadata.get("input_size", len(FEATURES))) != len(FEATURES):
            raise ValueError("Model must accept seven input features.")
        if int(metadata.get("output_size", len(HORIZONS))) != len(HORIZONS):
            raise ValueError("Model must produce five forecast values.")

        config = metadata.get("config", {})
        feature_scaler = joblib.load(folder / "feature_scaler.pkl")
        target_scaler = joblib.load(folder / "target_scaler.pkl")

        if expected_type.lower() == "gru":
            model = MultiHorizonGRU(
                input_size=len(FEATURES),
                hidden_size=int(config.get("hidden_size", 64)),
                num_layers=int(config.get("num_layers", 1)),
                fc_size=int(config.get("fc_size", 32)),
                dropout=float(config.get("dropout", 0.2)),
                output_size=len(HORIZONS),
            )
        elif expected_type.lower() == "mlp":
            model = MultiHorizonMLP(
                input_size=len(FEATURES),
                sequence_length=SEQUENCE_LENGTH,
                hidden1=int(config.get("hidden1", 64)),
                hidden2=int(config.get("hidden2", 32)),
                dropout=float(config.get("dropout", 0.1)),
                output_size=len(HORIZONS),
            )
        else:
            raise ValueError("Only GRU and MLP models are supported.")

        try:
            state = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(folder / "model.pth", map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        model.load_state_dict(state, strict=True)
        model.eval()

        if getattr(feature_scaler, "n_features_in_", len(FEATURES)) != len(FEATURES):
            raise ValueError("Feature scaler was not fitted on exactly seven features.")
        if getattr(target_scaler, "n_features_in_", 1) != 1:
            raise ValueError("Target scaler must be fitted on one PM2.5 target column.")

        bundle = {
            "model": model,
            "model_type": expected_type.lower(),
            "feature_scaler": feature_scaler,
            "target_scaler": target_scaler,
            "metadata": metadata,
        }
        return bundle, f"{expected_type.upper()} loaded successfully."

    except Exception as exc:
        return None, f"{expected_type.upper()} could not be loaded: {exc}"


def load_available_models(model_root: str) -> tuple[dict, dict]:
    """Load both final models independently; one may still load if the other fails."""
    bundles = {}
    statuses = {}
    root = Path(model_root)
    for model_name in ["GRU", "MLP"]:
        bundle, status = load_model_from_folder(str(root / model_name), model_name)
        statuses[model_name] = status
        if bundle is not None:
            bundles[model_name] = bundle
    return bundles, statuses


def build_model_comparison_table(model_bundles: dict) -> pd.DataFrame:
    """Read test metrics recorded with each exported final model."""
    rows = []
    for model_name, bundle in model_bundles.items():
        for metric in bundle["metadata"].get("test_metrics", []):
            rows.append({
                "Model": model_name,
                "Horizon": f"+{metric.get('Horizon')}h",
                "Test samples": metric.get("Samples"),
                "MAE (µg/m³)": metric.get("MAE"),
                "RMSE (µg/m³)": metric.get("RMSE"),
                "R²": metric.get("R2"),
            })
    return pd.DataFrame(rows)


def predict_five_horizons(
    window: pd.DataFrame,
    model_bundle: dict | None,
    fallback_pm25: float,
) -> tuple[np.ndarray, str]:
    """Return forecasts in µg/m³ and identify which model produced them."""
    if model_bundle is None:
        return np.repeat(float(fallback_pm25), len(HORIZONS)), "Persistence baseline"

    try:
        values = window[FEATURES].to_numpy(dtype=float)
        feature_scaler = model_bundle["feature_scaler"]
        target_scaler = model_bundle["target_scaler"]
        model = model_bundle["model"]

        scaled = feature_scaler.transform(values)
        tensor = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            prediction_scaled = model(tensor).cpu().numpy().reshape(-1, 1)

        prediction = target_scaler.inverse_transform(prediction_scaled).reshape(-1)
        prediction = np.maximum(prediction, 0.0)
        return prediction, f"Trained {model_bundle['model_type'].upper()} model"

    except Exception as exc:
        st.warning(
            f"Neural inference could not be completed ({exc}). "
            "The app is showing the persistence baseline instead."
        )
        return np.repeat(float(fallback_pm25), len(HORIZONS)), "Persistence baseline fallback"


def render_forecast(
    origin: pd.Timestamp,
    window: pd.DataFrame,
    model_bundle: dict | None,
    fallback_pm25: float,
    source_label: str,
) -> np.ndarray:
    predictions, model_label = predict_five_horizons(
        window, model_bundle, fallback_pm25
    )
    forecast_times = [origin + pd.Timedelta(hours=h) for h in HORIZONS]
    forecast_df = pd.DataFrame({
        "Horizon": [f"+{h} hour" if h == 1 else f"+{h} hours" for h in HORIZONS],
        "Forecast time (IST)": [t.strftime("%d %b %Y, %H:%M") for t in forecast_times],
        "Predicted PM2.5 (µg/m³)": np.round(predictions, 2),
    })

    st.subheader("PM2.5 forecast")
    st.caption(f"Data source: {source_label}  |  Forecast method: {model_label}")
    c1, c2, c3 = st.columns(3)
    c1.metric("+1 hour", f"{predictions[0]:.2f} µg/m³")
    c2.metric("+6 hours", f"{predictions[2]:.2f} µg/m³")
    c3.metric("+24 hours", f"{predictions[4]:.2f} µg/m³")
    st.dataframe(forecast_df, hide_index=True, use_container_width=True)
    # Use Matplotlib and Streamlit's PNG renderer for dependable display.
    # This avoids the blank-axis/no-mark rendering issue seen with Vega/Altair.
    forecast_values = np.asarray(predictions, dtype=float)
    valid = np.isfinite(forecast_values)
    if valid.any():
        fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
        x_positions = np.arange(len(HORIZONS))[valid]
        y_values = forecast_values[valid]
        ax.plot(
            x_positions,
            y_values,
            marker="o",
            markersize=8,
            linewidth=2.5,
        )
        ax.set_xticks(x_positions)
        ax.set_xticklabels([f"+{h}h" for h, keep in zip(HORIZONS, valid) if keep])
        ax.set_xlabel("Forecast horizon")
        ax.set_ylabel("Predicted PM2.5 (µg/m³)")
        ax.set_title("PM2.5 forecast across prediction horizons")
        low = float(np.min(y_values))
        high = float(np.max(y_values))
        pad = max((high - low) * 0.15, abs(high) * 0.04, 1.0)
        ax.set_ylim(max(0.0, low - pad), high + pad)
        ax.grid(True, alpha=0.3)
        for x, y in zip(x_positions, y_values):
            ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(f"Forecast chart contains {int(valid.sum())} plotted horizon points.")
    else:
        st.warning("Forecast values are unavailable for charting.")

    if model_bundle is None:
        st.info(
            "This is a persistence baseline: it carries the latest PM2.5 value "
            "forward to each horizon. It is a transparent fallback, not a trained "
            "neural-network prediction. The trained model can be connected when "
            "the final model files are ready."
        )

    # Do not cap a model output; disclose predictions outside the observed
    # historical PM2.5 range so users can interpret them cautiously.
    if source_label.startswith("OpenAQ") and np.any(predictions > XKDR_OBSERVED_PM25_MAX):
        st.warning(
            f"At least one live-model prediction exceeds the maximum PM2.5 "
            f"value observed in the supplied XKDR history ({XKDR_OBSERVED_PM25_MAX:.2f} µg/m³). "
            "The prediction is displayed but should be treated as out-of-range."
        )

    return np.asarray(predictions, dtype=float)


# -----------------------------------------------------------------------------
# OpenAQ live source
# -----------------------------------------------------------------------------

def parse_openaq_period(record: dict) -> pd.Timestamp | pd.NaT:
    period = record.get("period") or {}
    end_obj = period.get("datetimeTo") or {}
    start_obj = period.get("datetimeFrom") or {}
    value = end_obj.get("local") or end_obj.get("utc")
    if not value:
        value = start_obj.get("local") or start_obj.get("utc")
    if not value:
        return pd.NaT
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(TIMEZONE)
    else:
        timestamp = timestamp.tz_convert(TIMEZONE)
    return timestamp.floor("h")


def openaq_get(url: str, headers: dict, params: dict | None = None) -> dict:
    response = requests.get(url, headers=headers, params=params, timeout=30)
    if response.status_code == 401 or response.status_code == 403:
        raise RuntimeError("OpenAQ rejected the API key. Check your key in Streamlit Secrets.")
    if response.status_code == 429:
        raise RuntimeError("OpenAQ rate limit reached. Wait briefly and refresh the app.")
    response.raise_for_status()
    return response.json()


def normalise_unit(unit: Any) -> str:
    """Normalize common OpenAQ unit spellings without changing their meaning."""
    token = str(unit or "").strip().lower()
    token = (
        token.replace("μ", "u")
        .replace("µ", "u")
        .replace("³", "3")
        .replace("²", "2")
        .replace("°", "")
        .replace("^", "")
    )
    token = re.sub(r"\s+", "", token)
    return token


def convert_openaq_to_model_unit(
    value: float,
    source_unit: str,
    feature: str,
    temperature_c: float = GAS_REFERENCE_TEMPERATURE_C,
    pressure_kpa: float = GAS_REFERENCE_PRESSURE_KPA,
) -> tuple[float, str]:
    """
    Convert an OpenAQ reading to the feature unit used during XKDR training.

    Gas ppb/ppm conversions use the ideal-gas relationship at the stated
    reference temperature and pressure. They are explicit approximations
    because pressure is not one of the model's input features.
    """
    x = float(value)
    unit = normalise_unit(source_unit)

    # Direct unit matches and simple mass-concentration conversions.
    if feature in {"PM2.5", "PM10", "NO2", "Ozone"}:
        if unit in {"ug/m3", "µg/m3"}:
            return x, "No conversion (µg/m³)"
        if unit == "mg/m3":
            return x * 1000.0, "mg/m³ → µg/m³"
        target_is_ug = True

    elif feature == "CO":
        if unit == "mg/m3":
            return x, "No conversion (mg/m³)"
        if unit == "ug/m3":
            return x / 1000.0, "µg/m³ → mg/m³"
        target_is_ug = False

    elif feature == "RH":
        if unit in {"%", "percent", "pct"}:
            return x, "No conversion (%)"
        if unit in {"fraction", "1"}:
            return x * 100.0, "Fraction → %"
        raise ValueError(f"Unsupported RH unit: {source_unit!r}")

    elif feature == "AT":
        if unit in {"c", "degc", "celsius"}:
            return x, "No conversion (°C)"
        if unit in {"f", "degf", "fahrenheit"}:
            return (x - 32.0) * 5.0 / 9.0, "°F → °C"
        raise ValueError(f"Unsupported temperature unit: {source_unit!r}")

    else:
        raise ValueError(f"Unknown model feature: {feature}")

    # NO2, CO and Ozone can be supplied as gas volume fractions.
    if feature not in GAS_MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Unit {source_unit!r} cannot be converted for feature {feature}."
        )
    if unit not in {"ppb", "ppm"}:
        raise ValueError(
            f"Unsupported unit {source_unit!r} for {feature}; "
            f"expected mass concentration or ppb/ppm."
        )

    temperature_k = float(temperature_c) + 273.15
    if temperature_k <= 0 or pressure_kpa <= 0:
        raise ValueError("Invalid reference temperature or pressure.")

    molar_volume_l_mol = (
        GAS_CONSTANT_KPA_L_PER_MOL_K * temperature_k / pressure_kpa
    )
    value_ppm = x / 1000.0 if unit == "ppb" else x
    mass_mg_m3 = (
        value_ppm * GAS_MOLECULAR_WEIGHTS[feature] / molar_volume_l_mol
    )

    if target_is_ug:
        return (
            mass_mg_m3 * 1000.0,
            f"{unit} → µg/m³ (assumes {temperature_c:.0f}°C, "
            f"{pressure_kpa:.3f} kPa)",
        )

    return (
        mass_mg_m3,
        f"{unit} → mg/m³ (assumes {temperature_c:.0f}°C, "
        f"{pressure_kpa:.3f} kPa)",
    )


@st.cache_data(ttl=900, show_spinner=False)
def fetch_openaq_window(
    api_key: str,
    fallback_medians_tuple: tuple,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Fetch hourly Powai readings, convert to XKDR model units, and build
    a 24-hour input window. Only short gaps are filled from nearby readings;
    long gaps and fully stale sensors use the model's training median.
    """
    headers = {"X-API-Key": api_key}
    now = pd.Timestamp.now(tz=TIMEZONE)
    end_time = now.floor("h")
    input_index = pd.date_range(
        end=end_time, periods=SEQUENCE_LENGTH, freq="h", tz=TIMEZONE
    )
    query_start = input_index[0] - pd.Timedelta(hours=24)
    fallback_medians = dict(zip(FEATURES, fallback_medians_tuple))

    catalogue_data = openaq_get(
        f"{OPENAQ_BASE_URL}/locations/{OPENAQ_LOCATION_ID}/sensors",
        headers,
    )
    sensors = catalogue_data.get("results", [])
    sensor_by_id = {
        int(sensor["id"]): sensor
        for sensor in sensors
        if sensor.get("id") is not None
    }

    window = pd.DataFrame(index=input_index, columns=FEATURES, dtype=float)
    audit_rows = []

    for feature in FEATURES:
        sensor_id = OPENAQ_SENSOR_IDS[feature]
        sensor = sensor_by_id.get(sensor_id)
        source_unit = None
        raw_latest_value = np.nan
        latest_timestamp = pd.NaT
        conversion_note = "No reading available"
        unit_error = None
        converted_points: list[tuple[pd.Timestamp, float]] = []

        if sensor:
            source_unit = (sensor.get("parameter") or {}).get("units")
            latest = sensor.get("latest") or {}
            raw_latest_value = pd.to_numeric(
                latest.get("value"), errors="coerce"
            )
            latest_dt_obj = latest.get("datetime") or {}
            latest_dt_text = (
                latest_dt_obj.get("local") or latest_dt_obj.get("utc")
            )
            if latest_dt_text:
                latest_timestamp = pd.Timestamp(latest_dt_text)
                if latest_timestamp.tzinfo is None:
                    latest_timestamp = latest_timestamp.tz_localize(TIMEZONE)
                else:
                    latest_timestamp = latest_timestamp.tz_convert(TIMEZONE)
                latest_timestamp = latest_timestamp.floor("h")

        if not sensor:
            unit_error = f"Configured sensor ID {sensor_id} was not returned by the location catalogue."
        elif not source_unit:
            unit_error = "OpenAQ sensor catalogue did not provide a measurement unit."
        else:
            # Validate the unit before accepting any readings from the sensor.
            try:
                convert_openaq_to_model_unit(
                    1.0, source_unit, feature
                )
            except ValueError as exc:
                unit_error = str(exc)

        if unit_error is None:
            # Retrieve hourly averages. Convert every reading before it enters
            # the model input window, using the unit declared by OpenAQ.
            try:
                hourly_data = openaq_get(
                    f"{OPENAQ_BASE_URL}/sensors/{sensor_id}/hours",
                    headers,
                    params={
                        "datetime_from": query_start.isoformat(),
                        "datetime_to": end_time.isoformat(),
                        "limit": 100,
                        "page": 1,
                    },
                )
                for record in hourly_data.get("results", []):
                    timestamp = parse_openaq_period(record)
                    raw_value = pd.to_numeric(
                        record.get("value"), errors="coerce"
                    )
                    if pd.notna(timestamp) and pd.notna(raw_value):
                        converted_value, conversion_note = (
                            convert_openaq_to_model_unit(
                                float(raw_value), source_unit, feature
                            )
                        )
                        converted_points.append(
                            (timestamp, float(converted_value))
                        )
            except requests.RequestException:
                # Continue with the catalogue's latest reading if the hourly
                # endpoint is temporarily unavailable.
                pass

            if pd.notna(raw_latest_value) and pd.notna(latest_timestamp):
                converted_latest_value, conversion_note = (
                    convert_openaq_to_model_unit(
                        float(raw_latest_value), source_unit, feature
                    )
                )
                converted_points.append(
                    (latest_timestamp, float(converted_latest_value))
                )
            else:
                converted_latest_value = np.nan
        else:
            converted_latest_value = np.nan

        if converted_points:
            points_df = pd.DataFrame(
                converted_points, columns=["timestamp", "value"]
            )
            series = (
                points_df.drop_duplicates("timestamp", keep="last")
                .set_index("timestamp")["value"]
                .sort_index()
            )
            actual_window = series.reindex(input_index)
            observed_hours = int(actual_window.notna().sum())
            last_timestamp = series.index.max()
            last_converted_value = float(series.loc[last_timestamp])

            # Fill only very short local gaps from neighbouring observations.
            short_filled = actual_window.ffill(
                limit=MAX_SHORT_GAP_FILL_HOURS
            ).bfill(limit=MAX_SHORT_GAP_FILL_HOURS)
            short_gap_filled_hours = int(
                short_filled.notna().sum() - observed_hours
            )

            median_value = fallback_medians.get(feature, np.nan)
            median_substituted_hours = int(short_filled.isna().sum())
            if median_substituted_hours and np.isfinite(median_value):
                short_filled = short_filled.fillna(float(median_value))
            series_window = short_filled
        else:
            observed_hours = 0
            short_gap_filled_hours = 0
            median_substituted_hours = SEQUENCE_LENGTH
            last_timestamp = latest_timestamp
            last_converted_value = (
                float(converted_latest_value)
                if pd.notna(converted_latest_value)
                else np.nan
            )
            median_value = fallback_medians.get(feature, np.nan)
            series_window = pd.Series(
                np.nan, index=input_index, dtype=float
            )
            if np.isfinite(median_value):
                series_window[:] = float(median_value)

        # If no training median is available, leave NaN for the downstream
        # last-resort handling (the normal deployed path has both model bundles).
        if series_window.isna().any():
            median_value = fallback_medians.get(feature, np.nan)
            if np.isfinite(median_value):
                series_window = series_window.fillna(float(median_value))

        window[feature] = series_window.to_numpy(dtype=float)

        if pd.notna(last_timestamp):
            age_hours = max(
                0.0,
                (now - last_timestamp.to_pydatetime()).total_seconds() / 3600,
            )
        else:
            age_hours = np.nan

        if unit_error:
            status = "Unit unsupported — training median used"
        elif not np.isfinite(last_converted_value):
            status = "Unavailable — training median used"
        elif not np.isfinite(age_hours):
            status = "Age unknown — check feed"
        elif age_hours > FRESHNESS_LIMIT_HOURS:
            status = (
                "Stale — actual recent values retained where available; "
                "gaps use training median"
            )
        elif observed_hours < 18:
            status = "Partial — short gaps filled; remaining gaps use median"
        elif median_substituted_hours > 0:
            status = "Mostly fresh — some gaps use training median"
        else:
            status = "Fresh"

        # Latest raw value is retained for audit; converted value is expressed
        # in the units expected by the model.
        audit_rows.append({
            "Feature": feature,
            "Latest OpenAQ value": (
                round(float(raw_latest_value), 6)
                if pd.notna(raw_latest_value) else None
            ),
            "OpenAQ unit": source_unit or "Unknown",
            "Latest converted value": (
                round(float(last_converted_value), 6)
                if np.isfinite(last_converted_value) else None
            ),
            "Model input unit": MODEL_INPUT_UNITS[feature],
            "Conversion applied": conversion_note if not unit_error else unit_error,
            "Last reading (IST)": (
                last_timestamp.strftime("%d %b %Y, %H:%M")
                if pd.notna(last_timestamp) else "Not available"
            ),
            "Age (hours)": (
                round(age_hours, 1) if np.isfinite(age_hours) else None
            ),
            "Observed hours in 24h window": observed_hours,
            "Short-gap-filled hours": short_gap_filled_hours,
            "Training-median-filled hours": median_substituted_hours,
            "Status": status,
        })

    audit = pd.DataFrame(audit_rows)
    return window, audit, now


def render_openaq_tab(model_bundle: dict | None) -> None:
    st.subheader("Live air-quality data — Powai, Mumbai")
    st.caption(
        "Source: OpenAQ API · Powai MPCB monitoring location "
        "(also identified as XKDR site_5112 in the supplied historical dataset)"
    )

    st.info(
        "OpenAQ and XKDR identify the same Powai monitoring location, but their "
        "published records can still differ in timing, aggregation, sensor reporting "
        "and quality processing. The live pipeline converts declared sensor units "
        "to the units used by model training and reports stale or substituted data."
    )

    api_key = None
    try:
        api_key = st.secrets.get("OPENAQ_API_KEY")
    except Exception:
        api_key = None

    if not api_key:
        api_key = st.text_input(
            "OpenAQ API key",
            type="password",
            help="For deployment, save this as OPENAQ_API_KEY in Streamlit Secrets.",
        )

    if not api_key:
        st.warning("Enter your OpenAQ API key to load the live readings.")
        return

    fallback_medians = get_training_medians(model_bundle)
    medians_tuple = tuple(
        float(fallback_medians[f])
        if np.isfinite(fallback_medians[f]) else float("nan")
        for f in FEATURES
    )

    refresh = st.button("Refresh OpenAQ readings", type="primary")
    if refresh:
        fetch_openaq_window.clear()

    try:
        with st.spinner("Fetching and converting OpenAQ hourly readings..."):
            live_window, audit, now = fetch_openaq_window(
                api_key, medians_tuple
            )
    except Exception as exc:
        st.error(f"Could not retrieve OpenAQ data: {exc}")
        return

    stale_count = int(
        audit["Status"].str.startswith("Stale").sum()
    )
    unavailable_count = int(
        audit["Status"].str.startswith("Unavailable").sum()
    )
    unit_issue_count = int(
        audit["Status"].str.startswith("Unit unsupported").sum()
    )
    partial_count = int(
        audit["Status"].str.startswith("Partial").sum()
        + audit["Status"].str.startswith("Mostly fresh").sum()
    )
    pm25_status = audit.loc[
        audit["Feature"] == "PM2.5", "Status"
    ].iloc[0]

    if (
        stale_count >= 1
        or pm25_status != "Fresh"
        or unavailable_count > 0
        or unit_issue_count > 0
        or partial_count >= 3
    ):
        st.warning(
            f"Data-quality warning: {stale_count} stale feeds, "
            f"{partial_count} partial/partly substituted feeds, "
            f"{unavailable_count} unavailable feeds and "
            f"{unit_issue_count} unsupported-unit feeds. "
            "A best-effort forecast will still be generated; inspect the audit."
        )
    else:
        st.success("All required feeds are recent and unit conversions completed.")

    st.markdown("#### Sensor audit and unit conversion")
    st.dataframe(audit, hide_index=True, use_container_width=True)

    st.caption(
        "For ppb/ppm gas readings, conversion to mass concentration uses the "
        f"reference conditions {GAS_REFERENCE_TEMPERATURE_C:.0f}°C and "
        f"{GAS_REFERENCE_PRESSURE_KPA:.3f} kPa. This is an explicit approximation."
    )

    st.subheader("24-hour model input window (XKDR training units)")
    st.dataframe(live_window, use_container_width=True)

    # Keep the lookup aligned with the audit column created in
    # fetch_openaq_window(): "Latest converted value".
    pm25_audit_rows = audit.loc[audit["Feature"] == "PM2.5"]
    if pm25_audit_rows.empty:
        st.error("The OpenAQ audit did not return a PM2.5 sensor row.")
        return
    if "Latest converted value" not in audit.columns:
        st.error(
            "The OpenAQ audit is missing the 'Latest converted value' column. "
            "Please refresh the readings or check the application logs."
        )
        return
    last_pm25 = pm25_audit_rows["Latest converted value"].iloc[0]

    if last_pm25 is None or pd.isna(last_pm25):
        last_pm25 = (
            float(model_bundle["target_scaler"].center_[0])
            if model_bundle is not None
            and hasattr(model_bundle["target_scaler"], "center_")
            else np.nan
        )

    if not np.isfinite(last_pm25):
        st.error(
            "No PM2.5 reading or training fallback is available; "
            "a forecast cannot be calculated."
        )
        return

    # The fetch function uses recent observations, short-gap fills and training
    # medians for long gaps. This is a final guard for deployments without scalers.
    usable_window = live_window.copy()
    for feature in FEATURES:
        if usable_window[feature].isna().any():
            if model_bundle is not None:
                fallback = float(
                    model_bundle["feature_scaler"].center_[FEATURES.index(feature)]
                )
            else:
                fallback = 0.0
            usable_window[feature] = usable_window[feature].fillna(fallback)

    if model_bundle is not None:
        scaled_input = model_bundle["feature_scaler"].transform(
            usable_window[FEATURES].to_numpy(dtype=float)
        )
        robust_abs = np.abs(scaled_input)
        max_deviation = float(np.nanmax(robust_abs))
        outlier_columns = []
        for i, feature in enumerate(FEATURES):
            feature_max = float(np.nanmax(robust_abs[:, i]))
            if feature_max > ROBUST_INPUT_WARNING_LIMIT:
                outlier_columns.append(
                    f"{feature} (max {feature_max:.1f} IQR from centre)"
                )

        if outlier_columns:
            st.warning(
                "Input-distribution warning: these features contain values more "
                f"than {ROBUST_INPUT_WARNING_LIMIT:.0f} training IQRs from the "
                "training median: " + ", ".join(outlier_columns) +
                ". Predictions are displayed but may be unreliable."
            )
        else:
            st.caption(
                f"Input-distribution check: maximum absolute robust-scaled "
                f"deviation is {max_deviation:.2f} IQR."
            )

    render_forecast(
        origin=now.floor("h"),
        window=usable_window,
        model_bundle=model_bundle,
        fallback_pm25=float(last_pm25),
        source_label="OpenAQ Powai",
    )

    st.warning(
        "Interpretation limitation: both data catalogues identify the Powai "
        "MPCB monitoring location, but the two services may differ in timestamps, "
        "aggregation and quality processing. Gas ppb/ppm conversions use the "
        "reference conditions shown above. Stale or missing hours are replaced "
        "with the model's training median after only short gaps are filled. "
        "Live forecasts remain experimental until overlapping OpenAQ and XKDR "
        "hourly readings have been compared and forecast performance at this "
        "station has been validated."
    )


# -----------------------------------------------------------------------------
# Historical XKDR CSV tab
# -----------------------------------------------------------------------------

def render_historical_tab(model_bundle: dict | None) -> None:
    st.subheader("Historical forecasting using XKDR data")
    st.write(
        "Upload the prepared XKDR wide-format CSV. AirCast AI will identify the "
        "seven model features, align the observations hourly and let you select "
        "a historical forecast origin."
    )

    uploaded = st.file_uploader(
        "Upload AirCastAI_wide_data.csv",
        type=["csv"],
        key="xkdr_csv_uploader",
        help="Use the XKDR wide-format CSV with a timestamp column and pollutant/weather columns.",
    )

    if uploaded is None:
        st.info("Upload your XKDR historical CSV to explore the data and generate a forecast.")
        return

    try:
        data, load_message = load_xkdr_csv(uploaded.getvalue())
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        return

    st.success(load_message)
    first_valid = data.index.min()
    last_valid = data.index.max()
    p1, p2, p3 = st.columns(3)
    p1.metric("Hourly rows", f"{len(data):,}")
    p2.metric("Start date", first_valid.strftime("%d %b %Y"))
    p3.metric("End date", last_valid.strftime("%d %b %Y"))

    st.markdown("#### PM2.5 overview")
    pm = pd.to_numeric(data["PM2.5"], errors="coerce").dropna()
    if not pm.empty:
        # Daily aggregate preserves missing days as NaN, so a long data gap
        # appears as a break rather than a misleading continuous line.
        daily_pm = pd.to_numeric(data["PM2.5"], errors="coerce").resample("D").mean()
        plot_values = daily_pm.to_numpy(dtype=float)
        plot_dates = daily_pm.index.tz_localize(None).to_pydatetime()
        finite_values = plot_values[np.isfinite(plot_values)]

        if len(finite_values) > 0:
            fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
            ax.plot(
                plot_dates,
                plot_values,
                linewidth=1.5,
                marker=".",
                markersize=2.5,
            )
            ax.set_title("Historical daily mean PM2.5 — Mumbai")
            ax.set_xlabel("Date")
            ax.set_ylabel("Daily mean PM2.5 (µg/m³)")
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
            fig.autofmt_xdate(rotation=0, ha="center")
            ax.grid(True, alpha=0.3)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption(
                f"Historical chart contains {len(finite_values):,} daily observations. "
                f"PM2.5 range: {finite_values.min():.2f}–{finite_values.max():.2f} µg/m³."
            )
        else:
            st.warning("PM2.5 observations were found, but no daily values could be plotted.")
        d1, d2, d3 = st.columns(3)
        d1.metric("Mean PM2.5", f"{pm.mean():.2f} µg/m³")
        d2.metric("Median PM2.5", f"{pm.median():.2f} µg/m³")
        d3.metric("Missing PM2.5", f"{data['PM2.5'].isna().mean() * 100:.1f}%")

    st.markdown("#### Select a historical forecast origin")
    available_dates = sorted(set(data.index.date))
    selected_date = st.date_input(
        "Date",
        value=available_dates[-1],
        min_value=available_dates[0],
        max_value=available_dates[-1],
        key="historical_forecast_date",
    )

    day_rows = data.loc[[timestamp.date() == selected_date for timestamp in data.index]]
    if day_rows.empty:
        st.warning("There are no rows for this date. Select another date.")
        return

    time_options = [timestamp.strftime("%H:%M") for timestamp in day_rows.index]
    selected_time = st.selectbox("Forecast origin time (IST)", time_options, index=len(time_options) - 1)
    origin = pd.Timestamp(f"{selected_date.isoformat()} {selected_time}", tz=TIMEZONE)

    medians = get_training_medians(model_bundle)
    window, window_audit = build_window(data, origin, medians)

    st.markdown("#### 24-hour input window")
    st.dataframe(window, use_container_width=True)
    missing_total = int(window_audit["Missing in 24h window"].sum())
    if missing_total:
        st.warning(
            f"The selected 24-hour window contained {missing_total} missing feature values. "
            "The app filled gaps using nearby observations and, where necessary, "
            "a median fallback. See the audit below."
        )
    st.dataframe(window_audit, hide_index=True, use_container_width=True)

    fallback_pm25 = float(window["PM2.5"].iloc[-1])
    render_forecast(
        origin=origin,
        window=window,
        model_bundle=model_bundle,
        fallback_pm25=fallback_pm25,
        source_label="XKDR historical CSV",
    )


# -----------------------------------------------------------------------------
# Model archive extraction
# -----------------------------------------------------------------------------

def prepare_model_archive() -> dict:
    """Extract the current repository ZIP and report exactly what was found."""
    info = {
        "archive_path": str(MODEL_ARCHIVE),
        "archive_found": MODEL_ARCHIVE.is_file(),
        "archive_size_bytes": MODEL_ARCHIVE.stat().st_size if MODEL_ARCHIVE.is_file() else 0,
        "zip_entries": [],
        "extracted_files": [],
        "model_file_counts": {"GRU": [], "MLP": []},
        "error": None,
    }
    if not MODEL_ARCHIVE.is_file():
        info["error"] = "AirCastAI_Models.zip was not found beside app.py in the GitHub repository."
        return info

    allowed_files = {"model.pth", "feature_scaler.pkl", "target_scaler.pkl", "metadata.json"}
    try:
        # Remove previous extraction so the app cannot accidentally use stale files.
        for model_name in ("GRU", "MLP"):
            folder = MODEL_DIR / model_name
            if folder.exists():
                import shutil
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(MODEL_ARCHIVE, "r") as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise zipfile.BadZipFile(f"Corrupt ZIP member: {bad_member}")

            members = [m for m in archive.infolist() if not m.is_dir()]
            info["zip_entries"] = [m.filename for m in members]

            for member in members:
                # ZIP paths always use '/', including archives created on Windows.
                parts = [part for part in member.filename.replace("\\", "/").split("/") if part]
                model_positions = [i for i, part in enumerate(parts) if part.upper() in {"GRU", "MLP"}]
                if not model_positions:
                    continue
                model_index = model_positions[-1]
                if model_index + 1 >= len(parts):
                    continue
                model_name = parts[model_index].upper()
                filename = parts[-1]
                if filename not in allowed_files:
                    continue

                destination = MODEL_DIR / model_name / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member, "r") as source, destination.open("wb") as target:
                    target.write(source.read())
                info["extracted_files"].append(str(destination.relative_to(APP_DIR)))
                info["model_file_counts"][model_name].append(filename)

        for model_name in ("GRU", "MLP"):
            found = set(info["model_file_counts"][model_name])
            missing = sorted(allowed_files - found)
            if missing:
                info.setdefault("archive_model_warnings", {})[model_name] = (
                    "ZIP is missing: " + ", ".join(missing)
                )

    except zipfile.BadZipFile as exc:
        info["error"] = f"AirCastAI_Models.zip is invalid or corrupted: {exc}"
    except Exception as exc:
        info["error"] = f"Model ZIP extraction failed: {type(exc).__name__}: {exc}"
    return info


# -----------------------------------------------------------------------------
# Main page
# -----------------------------------------------------------------------------

def main() -> None:
    st.title("🌫️ AirCast AI")
    st.caption("Hourly PM2.5 forecasting dashboard | Mumbai")

    archive_info = prepare_model_archive()
    if archive_info.get("error"):
        st.error(archive_info["error"])
    model_bundles, model_statuses = load_available_models(str(MODEL_DIR))
    model_bundle = None
    with st.sidebar:
        st.header("AirCast AI")
        st.caption("Data source and model status")
        if model_bundles:
            # Prefer GRU by default, but make every successfully loaded model selectable.
            model_options = list(model_bundles.keys())
            default_index = model_options.index("GRU") if "GRU" in model_options else 0
            selected_model_name = st.selectbox(
                "Forecasting model",
                options=model_options,
                index=default_index,
                help="Choose the final GRU or MLP model. Both use the same input features and forecast horizons.",
            )
            model_bundle = model_bundles[selected_model_name]
            st.success(f"{selected_model_name} model loaded successfully")
            st.caption("Available models: " + ", ".join(model_options))
            if len(model_options) < 2:
                missing_names = [name for name in ["GRU", "MLP"] if name not in model_bundles]
                st.warning(
                    "Only " + ", ".join(model_options) + " loaded. "
                    + ", ".join(missing_names) + " did not load. See the Model loading report on the main page."
                )
        else:
            st.warning("No trained model bundles loaded. The app will use the persistence baseline.")

        # Always expose diagnostics, including when one model loaded and another failed.
        with st.expander(
            "Model loading diagnostics",
            expanded=("MLP" not in model_bundles or "GRU" not in model_bundles),
        ):
            st.write("**Model ZIP found:**", archive_info.get("archive_found"))
            st.write("**ZIP path:**", archive_info.get("archive_path"))
            st.write("**ZIP size:**", f"{archive_info.get('archive_size_bytes', 0):,} bytes")
            if archive_info.get("error"):
                st.error(archive_info["error"])
            st.write("**Extracted model files:**")
            extracted = archive_info.get("extracted_files", [])
            st.code("\n".join(extracted) if extracted else "No recognised GRU/MLP artefact files were extracted.")
            st.write("**Archive contents:**")
            entries = archive_info.get("zip_entries", [])
            st.code("\n".join(entries) if entries else "Archive not found or empty.")
            st.write("**Individual model load results:**")
            for name in ["GRU", "MLP"]:
                status = model_statuses.get(name, "No status returned.")
                if name in model_bundles:
                    st.success(f"{name}: {status}")
                else:
                    st.error(f"{name}: {status}")
            for name in ["GRU", "MLP"]:
                folder = MODEL_DIR / name
                present = sorted(p.name for p in folder.iterdir() if p.is_file()) if folder.exists() else []
                st.caption(f"Files currently in models/{name}/: " + (", ".join(present) if present else "none"))
        st.markdown("---")
        st.markdown("**Forecast horizons**")
        st.write("+1, +3, +6, +12 and +24 hours")
        st.markdown("---")
        st.caption("OpenAQ key is read from Streamlit Secrets. It is never stored in this code.")

    st.markdown(
        "Choose a data source below. Historical forecasts use your XKDR CSV. "
        "The live panel retrieves the latest available OpenAQ readings from Powai."
    )

    # Keep model diagnostics visible on the main page, not only in the sidebar.
    with st.expander("Model loading report (GRU and MLP)", expanded=(len(model_bundles) < 2)):
        st.write("**Archive found:**", archive_info.get("archive_found"))
        st.write("**Archive size:**", f"{archive_info.get('archive_size_bytes', 0):,} bytes")
        if archive_info.get("error"):
            st.error(archive_info["error"])
        if archive_info.get("archive_model_warnings"):
            for model_name, warning in archive_info["archive_model_warnings"].items():
                st.warning(f"{model_name}: {warning}")
        st.write("**Files extracted from ZIP:**")
        st.code("\n".join(archive_info.get("extracted_files", [])) or "No model files extracted.")
        st.write("**Model load results:**")
        for model_name in ("GRU", "MLP"):
            status = model_statuses.get(model_name, "No load status returned.")
            if model_name in model_bundles:
                st.success(f"{model_name}: {status}")
            else:
                st.error(f"{model_name}: {status}")
        st.write("**ZIP archive entries:**")
        st.code("\n".join(archive_info.get("zip_entries", [])) or "Archive entries unavailable.")

    historical_tab, live_tab, about_tab = st.tabs(
        ["📁 Historical CSV", "📡 OpenAQ live data", "ℹ️ About the project"]
    )

    with historical_tab:
        render_historical_tab(model_bundle)

    with live_tab:
        render_openaq_tab(model_bundle)

    with about_tab:
        st.subheader("Project information")
        st.markdown(
            """
            **AirCast AI** is a prototype for hourly PM2.5 forecasting in Mumbai.

            - Historical source: XKDR station `site_5112` data supplied as a CSV.
            - Live source: OpenAQ Powai location `6956`.
            - Model input: the previous 24 hourly observations for PM2.5, PM10, NO₂, CO, ozone, relative humidity and air temperature.
            - Forecast horizons: 1, 3, 6, 12 and 24 hours ahead.

            **Model selection:** The sidebar lets you choose either the final GRU or
            final MLP model. Both models use 24 hours of seven-feature input and
            directly predict PM2.5 at +1, +3, +6, +12 and +24 hours. If neither
            model bundle is present or loads successfully, the app uses a clearly
            labelled persistence baseline.

            To install both trained models, upload `AirCastAI_Models.zip` to the
            repository root. The app extracts its `GRU/` and `MLP/` folders at startup.

            **Live-data limitation:** OpenAQ location 6956 and XKDR site_5112 are
            both identified as the Powai MPCB monitoring location. The two services
            can still differ in measurement timing, aggregation and quality processing.
            Declared OpenAQ units are converted to the XKDR training units where a
            valid conversion is available. Gas ppb/ppm conversions use the reference
            conditions documented in the live-data panel. Stale and long-missing
            measurements are replaced with training medians after short-gap filling.
            Live forecasts remain experimental until overlapping readings and
            forecast performance are validated.
            """
        )
        st.markdown("**Model artefact files expected in `models/`:**")
        st.code(
            "models/\n"
            "├── GRU/\n"
            "│   ├── model.pth\n"
            "│   ├── feature_scaler.pkl\n"
            "│   ├── target_scaler.pkl\n"
            "│   └── metadata.json\n"
            "└── MLP/\n"
            "    ├── model.pth\n"
            "    ├── feature_scaler.pkl\n"
            "    ├── target_scaler.pkl\n"
            "    └── metadata.json",
            language="text",
        )
        comparison = build_model_comparison_table(model_bundles)
        if not comparison.empty:
            st.markdown("#### Final model test performance")
            st.dataframe(comparison, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
