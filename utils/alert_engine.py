# utils/alert_engine.py

import json
import os
from datetime import datetime

ALERTS_FILE = "data/alerts.json"

THRESHOLDS = {
    "turbidity":   5.0,
    "ph_low":      6.5,
    "ph_high":     8.5,
    "tds":         500.0,
    "temperature": 35.0,
}


# ─────────────────────────────────────────────
# Persistence
# ─────────────────────────────────────────────
def load_alerts() -> list:
    if not os.path.exists(ALERTS_FILE):
        return []
    try:
        with open(ALERTS_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def save_alert(alert: dict):
    os.makedirs("data", exist_ok=True)
    alerts = load_alerts()
    # Avoid saving duplicate alerts within the same minute
    if alerts:
        last = alerts[-1]
        if (last["parameter"] == alert["parameter"] and
                last["message"] == alert["message"] and
                last["timestamp"][:16] == alert["timestamp"][:16]):
            return
    alerts.append(alert)
    # Keep only last 500 alerts
    alerts = alerts[-500:]
    with open(ALERTS_FILE, "w") as f:
        json.dump(alerts, f, indent=2)


def create_alert(alert_type: str, parameter: str,
                 value: float, message: str, severity: str) -> dict:
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "type":      alert_type,
        "parameter": parameter,
        "value":     round(value, 3),
        "message":   message,
        "severity":  severity,
        "status":    "Active",
    }


# ─────────────────────────────────────────────
# Checks
# ─────────────────────────────────────────────
def check_thresholds(data: dict) -> list:
    alerts = []

    if data.get("turbidity", 0) > THRESHOLDS["turbidity"]:
        alerts.append(create_alert(
            "Threshold", "turbidity", data["turbidity"],
            "High turbidity — water may be unsafe to drink", "High"
        ))

    ph = data.get("ph", 7.0)
    if ph < THRESHOLDS["ph_low"]:
        alerts.append(create_alert(
            "Threshold", "pH", ph,
            f"pH too low ({ph:.1f}) — acidic water detected", "Medium"
        ))
    elif ph > THRESHOLDS["ph_high"]:
        alerts.append(create_alert(
            "Threshold", "pH", ph,
            f"pH too high ({ph:.1f}) — alkaline water detected", "Medium"
        ))

    if data.get("tds", 0) > THRESHOLDS["tds"]:
        alerts.append(create_alert(
            "Threshold", "TDS", data["tds"],
            "High dissolved solids (TDS) — check filtration", "Medium"
        ))

    if data.get("temperature", 0) > THRESHOLDS["temperature"]:
        alerts.append(create_alert(
            "Threshold", "temperature", data["temperature"],
            "High water temperature", "Low"
        ))

    return alerts


def detect_anomaly(current: dict, previous: dict) -> dict | None:
    if not previous:
        return None

    turb_delta = abs(current.get("turbidity", 0) - previous.get("turbidity", 0))
    if turb_delta > 3:
        return create_alert(
            "Anomaly", "turbidity", current["turbidity"],
            f"Sudden turbidity spike (+{turb_delta:.1f} NTU)", "High"
        )

    ph_delta = abs(current.get("ph", 7) - previous.get("ph", 7))
    if ph_delta > 1.5:
        return create_alert(
            "Anomaly", "pH", current["ph"],
            f"Sudden pH shift (+{ph_delta:.1f})", "Medium"
        )

    return None


def predict_next(history: list) -> dict | None:
    if len(history) < 2:
        return None

    last = history[-1].get("turbidity", 0)
    prev = history[-2].get("turbidity", 0)
    trend = last - prev
    predicted = last + trend

    if predicted > THRESHOLDS["turbidity"]:
        return create_alert(
            "Prediction", "turbidity", predicted,
            f"Turbidity rising — predicted to reach {predicted:.1f} NTU", "High"
        )

    return None


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────
def run_alert_checks(current_data: dict, history_data: list = None) -> list:
    generated = []

    generated.extend(check_thresholds(current_data))

    if history_data and len(history_data) >= 1:
        anomaly = detect_anomaly(current_data, history_data[-1])
        if anomaly:
            generated.append(anomaly)

    if history_data and len(history_data) >= 2:
        pred = predict_next(history_data)
        if pred:
            generated.append(pred)

    for alert in generated:
        save_alert(alert)

    return generated