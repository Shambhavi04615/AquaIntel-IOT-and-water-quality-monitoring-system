# utils/ml_predict.py
#
# ── Model map ────────────────────────────────────────────────────────────────
#
#  WQMS/water_quality_model.pkl   Extra Trees classifier
#                                  inputs : ph, turbidity, tds  (3 sensors)
#                                  output : safe / not safe + confidence
#
#  WQMS/anomaly_model.pkl         Isolation Forest
#                                  inputs : ph, turbidity, tds
#                                  output : normal / anomaly + score
#
#  Water_Quality_Model/
#    geo_source.py                 Rule-based source identifier
#    pollution_cause_model.py      RF → pollution level + causes + treatment
#    wqi_score.py                  WHO 7-param WQI (used by ML Detail page only)
#
#  utils/wqi_calculator.py         4-sensor WQI (used by Dashboard + Manual Test)
#
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WQMS_DIR  = os.path.join(BASE_DIR, "WQMS")
MODEL_DIR = os.path.join(BASE_DIR, "Water_Quality_Model")

for d in [WQMS_DIR, MODEL_DIR]:
    if d not in sys.path:
        sys.path.insert(0, d)

# ── Load WQMS .pkl files once at import ───────────────────────────────────────
_safety_bundle  = joblib.load(os.path.join(WQMS_DIR, "water_quality_model.pkl"))
_anomaly_bundle = joblib.load(os.path.join(WQMS_DIR, "anomaly_model.pkl"))

# ── Imports from Water_Quality_Model ─────────────────────────────────────────
from geo_source          import predict_source
from pollution_cause_model import analyze_pollution_causes
from wqi_score           import calculate_wqi as _wqi_score_full   # ML Detail page only

# ── Sensor defaults (used when a sensor is offline) ───────────────────────────
DEFAULTS = {
    "ph":          7.0,
    "turbidity":   3.9,
    "tds":         300.0,
    "temperature": 25.0,
    "conductivity": 426.0,
}

# Update this set as each new sensor goes live on ThingSpeak
LIVE_SENSORS = {"turbidity"}


# ─────────────────────────────────────────────────────────────────────────────
# Internal: feature engineering — must match training pipeline exactly
# Step 1 → impute raw sensor_cols (ph, turbidity, solids) ONLY
# Step 2 → engineer derived features from imputed values
# Step 3 → scale → select → predict
# ─────────────────────────────────────────────────────────────────────────────
def _build_features(ph: float, turbidity: float, solids: float,
                    conductivity: float = 426.0) -> pd.DataFrame:
    b = _safety_bundle

    # Step 1: impute the 3 raw sensor columns
    raw = pd.DataFrame([{"ph": ph, "turbidity": turbidity, "solids": solids}])
    imp = pd.DataFrame(b["imputer"].transform(raw), columns=b["sensor_cols"])

    ph_v   = float(imp["ph"][0])
    turb_v = float(imp["turbidity"][0])
    sol_v  = float(imp["solids"][0])

    # Step 2: engineer all features in the order the scaler expects
    row = {
        "ph":             ph_v,
        "turbidity":      turb_v,
        "solids":         sol_v,
        "ph_is_safe":     int(6.5 <= ph_v <= 8.5),
        "ph_deviation":   abs(ph_v - 7.0),
        "turbidity_safe": int(turb_v <= 5),
        "tds_safe":       int(sol_v <= 500),
        "safety_score":   int(6.5 <= ph_v <= 8.5) + int(turb_v <= 5) + int(sol_v <= 500),
        "log_solids":     np.log1p(sol_v),
        "tds_bucket":     0 if sol_v < 300 else 1 if sol_v < 600 else 2 if sol_v < 900 else 3,
        "conductivity":   conductivity,
        "ph_x_turbidity": ph_v * turb_v,
        "ph_x_tds":       ph_v * sol_v,
        "danger_index":   0,
    }

    df = pd.DataFrame([row])
    for col in b["all_features"]:          # fill any gap with 0
        if col not in df.columns:
            df[col] = 0
    return df[b["all_features"]]           # enforce column order


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC: WQMS Safety prediction
# Used by: Live Dashboard, ML Detail, Manual Test
# ─────────────────────────────────────────────────────────────────────────────
def predict_safety_wqms(ph: float, turbidity: float, tds: float,
                         conductivity: float = 426.0) -> dict:
    """
    Returns
    -------
    safe        : bool
    label       : str   — "SAFE TO DRINK" / "NOT SAFE TO DRINK"
    safe_prob   : str   — "73.2%"
    unsafe_prob : str   — "26.8%"
    confidence  : str   — probability of the winning class
    reasons     : list  — plain-English explanation of flags
    """
    b        = _safety_bundle
    df       = _build_features(ph, turbidity, tds, conductivity)
    scaled   = b["scaler"].transform(df)
    selected = b["selector"].transform(scaled)
    proba    = b["model"].predict_proba(selected)[0]   # [unsafe_prob, safe_prob]
    pred     = int(proba[1] >= b["threshold"])

    reasons = []
    if not (6.5 <= ph <= 8.5):
        reasons.append(f"pH {ph:.1f} is outside the safe range (6.5 – 8.5)")
    if turbidity > 5:
        reasons.append(f"Turbidity {turbidity:.1f} NTU exceeds WHO limit (5 NTU)")
    if tds > 500:
        reasons.append(f"TDS {tds:.0f} ppm exceeds WHO guideline (500 ppm)")

    return {
        "safe":        bool(pred == 1),
        "label":       "SAFE TO DRINK" if pred == 1 else "NOT SAFE TO DRINK",
        "safe_prob":   f"{proba[1] * 100:.1f}%",
        "unsafe_prob": f"{proba[0] * 100:.1f}%",
        "confidence":  f"{max(proba) * 100:.1f}%",
        "reasons":     reasons if reasons else ["All measured parameters within safe limits"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC: WQMS Anomaly detection
# Used by: Live Dashboard, ML Detail, Manual Test
# ─────────────────────────────────────────────────────────────────────────────
def detect_anomaly_wqms(ph: float, turbidity: float, tds: float) -> dict:
    """
    Returns
    -------
    is_anomaly  : bool
    label       : str
    description : str
    score       : float  — raw Isolation Forest score (lower = more anomalous)
    threshold   : float  — decision boundary
    """
    a   = _anomaly_bundle
    raw = pd.DataFrame([{"ph": ph, "turbidity": turbidity, "solids": tds}])[a["sensor_cols"]]
    imp = pd.DataFrame(a["imputer"].transform(raw), columns=a["sensor_cols"])
    sc  = a["scaler"].transform(imp)

    score      = float(a["model"].score_samples(sc)[0])
    is_anomaly = score < a["score_threshold"]

    return {
        "is_anomaly":  is_anomaly,
        "label":       "⚠️ Anomaly Detected" if is_anomaly else "✅ Normal",
        "description": (
            "Unusual combination of sensor values — possible contamination event or sensor fault."
            if is_anomaly else
            "Sensor readings match expected normal patterns."
        ),
        "score":     round(score, 6),
        "threshold": round(float(a["score_threshold"]), 6),
    }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC: WHO WQI (7-parameter) — for ML Detail page only
# Wraps wqi_score.calculate_wqi and normalises key names
# ─────────────────────────────────────────────────────────────────────────────
def get_who_wqi(readings: dict) -> dict:
    """
    Calls Water_Quality_Model/wqi_score.py.
    readings can include: ph, turbidity, do, bod, lead, mercury, arsenic

    Returns
    -------
    wqi_score       : float
    wqi_category    : str
    wqi_color       : str
    wqi_breakdown   : dict  — per-parameter sub-index scores
    """
    result = _wqi_score_full(readings)
    return {
        "wqi_score":    result.get("wqi_score",         0),
        "wqi_category": result.get("category",          "Unknown"),
        "wqi_color":    result.get("color",              "gray"),
        "wqi_breakdown":result.get("parameter_breakdown", {}),
    }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC: Pollution analysis — for ML Detail + Manual Test
# Wraps Water_Quality_Model/pollution_cause_model.py
# ─────────────────────────────────────────────────────────────────────────────
def get_pollution_analysis(data: dict) -> dict:
    """
    data keys: ph, turbidity, temperature, do, bod, lead, mercury, arsenic

    Returns
    -------
    severity        : str
    poll_confidence : float
    causes          : list[str]
    solutions       : list[str]
    """
    try:
        r = analyze_pollution_causes({
            "ph":          data.get("ph",          7.0),
            "turbidity":   data.get("turbidity",   3.9),
            "temperature": data.get("temperature", 25.0),
            "do":          data.get("do",          7.0),
            "bod":         data.get("bod",         3.0),
            "lead":        data.get("lead",        0.0),
            "mercury":     data.get("mercury",     0.0),
            "arsenic":     data.get("arsenic",     0.0),
        })
        return {
            "severity":        r.get("severity",           "Unknown"),
            "poll_confidence": r.get("confidence",         0),
            "causes":          r.get("identified_causes",  []),
            "solutions":       r.get("optimized_solutions",[]),
        }
    except Exception as e:
        import traceback; traceback.print_exc()
        return {
            "severity": "Error", "poll_confidence": 0,
            "causes": [str(e)], "solutions": [],
        }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC: Geo source — for Live Dashboard + ML Detail
# ─────────────────────────────────────────────────────────────────────────────
def get_source(data: dict) -> dict:
    """
    Wraps Water_Quality_Model/geo_source.predict_source.
    Returns source_type, source_icon, source_confidence, action, evidence, all_scores
    """
    try:
        r = predict_source(data)
        return {
            "source_type":       r.get("source_type",  "Unknown"),
            "source_icon":       r.get("icon",         "❓"),
            "source_confidence": r.get("confidence",   "0%"),
            "action":            r.get("action",       ""),
            "evidence":          r.get("evidence",     []),
            "all_scores":        r.get("all_scores",   []),
        }
    except Exception as e:
        import traceback; traceback.print_exc()
        return {
            "source_type": "Error", "source_icon": "❓",
            "source_confidence": "0%", "action": str(e),
            "evidence": [], "all_scores": [],
        }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC: get_predictions — main call used by Live Dashboard + ML Detail page
#
# Runs: WQMS safety + WQMS anomaly + geo source + pollution analysis
# Does NOT run wqi_score (caller uses wqi_calculator.calculate_wqi instead)
# ─────────────────────────────────────────────────────────────────────────────
def get_predictions(sensor_data: dict) -> dict:
    """
    sensor_data keys (from ThingSpeak / cache):
        ph, turbidity, tds, temperature, conductivity

    Returns a flat dict consumed by 1_Live_Dashboard.py and 3_ML_Prediction_Detail.py
    """
    ph           = float(sensor_data.get("ph",           DEFAULTS["ph"]))
    turbidity    = float(sensor_data.get("turbidity",    DEFAULTS["turbidity"]))
    tds          = float(sensor_data.get("tds",          DEFAULTS["tds"]))
    temperature  = float(sensor_data.get("temperature",  DEFAULTS["temperature"]))
    conductivity = float(sensor_data.get("conductivity", DEFAULTS["conductivity"]))

    try:
        safety   = predict_safety_wqms(ph, turbidity, tds, conductivity)
        anomaly  = detect_anomaly_wqms(ph, turbidity, tds)
        source   = get_source({
            "ph": ph, "turbidity": turbidity, "temperature": temperature,
            "conductivity": conductivity,
            "chloramines":    sensor_data.get("chloramines",    0.0),
            "sulfate":        sensor_data.get("sulfate",        333.0),
            "organic_carbon": sensor_data.get("organic_carbon", 14.0),
        })
        pollution = get_pollution_analysis({
            "ph": ph, "turbidity": turbidity, "temperature": temperature,
            "do": 7.0, "bod": 3.0,
            "lead": 0.0, "mercury": 0.0, "arsenic": 0.0,
        })

        return {
            # ── WQMS safety
            "safe":         safety["safe"],
            "label":        safety["label"],
            "confidence":   safety["confidence"],
            "safe_prob":    safety["safe_prob"],
            "unsafe_prob":  safety["unsafe_prob"],
            "reasons":      safety["reasons"],

            # ── WQMS anomaly
            "is_anomaly":    anomaly["is_anomaly"],
            "anomaly_label": anomaly["label"],
            "anomaly_desc":  anomaly["description"],
            "anomaly_score": anomaly["score"],

            # ── Geo source
            "source_type":       source["source_type"],
            "source_icon":       source["source_icon"],
            "source_confidence": source["source_confidence"],
            "action":            source["action"],
            "evidence":          source["evidence"],
            "all_scores":        source["all_scores"],

            # ── Pollution
            "severity":        pollution["severity"],
            "poll_confidence": pollution["poll_confidence"],
            "causes":          pollution["causes"],
            "solutions":       pollution["solutions"],

            # ── Sensor metadata
            "sensor_coverage": {k: (k in LIVE_SENSORS)
                                for k in ["turbidity", "ph", "tds", "temperature"]},
            "input": {
                "ph": ph, "turbidity": turbidity,
                "tds": tds, "temperature": temperature,
            },
        }

    except Exception as e:
        import traceback; traceback.print_exc()
        return _error_result(sensor_data, str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Fallback error dict (keeps pages from crashing on ML failure)
# ─────────────────────────────────────────────────────────────────────────────
def _error_result(sensor_data: dict, msg: str) -> dict:
    return {
        "safe": None, "label": "Prediction Error",
        "confidence": "0%", "safe_prob": "0%", "unsafe_prob": "0%",
        "reasons": [f"ML error: {msg}"],

        "is_anomaly": False, "anomaly_label": "Unknown",
        "anomaly_desc": "Could not run anomaly detection.", "anomaly_score": 0,

        "source_type": "Unknown", "source_icon": "❓",
        "source_confidence": "0%", "action": "Check system logs",
        "evidence": [], "all_scores": [],

        "severity": "Unknown", "poll_confidence": 0,
        "causes": [], "solutions": [],

        "sensor_coverage": {k: (k in LIVE_SENSORS)
                            for k in ["turbidity", "ph", "tds", "temperature"]},
        "input": sensor_data,
    }