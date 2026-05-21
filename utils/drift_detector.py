import json, os
import numpy as np
from datetime import datetime

DRIFT_FILE = "data/drift_state.json"

def load_drift_state():
    if not os.path.exists(DRIFT_FILE):
        return {}
    with open(DRIFT_FILE) as f:
        return json.load(f)

def save_drift_state(state):
    os.makedirs("data", exist_ok=True)
    with open(DRIFT_FILE, "w") as f:
        json.dump(state, f, indent=2)

def run_cusum(history_values: list, sensor: str) -> dict:
    """
    history_values : list of floats, chronological, at least 20 readings
    sensor         : "turbidity" | "ph" | "tds" | "temperature"
    """
    if len(history_values) < 20:
        return {"status": "insufficient_data", "drift": False}

    arr       = np.array(history_values)
    baseline  = float(np.mean(arr[:len(arr)//2]))   # first half = reference
    std       = float(np.std(arr[:len(arr)//2]))
    slack     = 0.5 * std
    threshold = 5.0 * std    # tunable

    state     = load_drift_state()
    s         = state.get(sensor, {"S_high": 0.0, "S_low": 0.0, "drift_since": None})

    S_high    = s["S_high"]
    S_low     = s["S_low"]

    # Run CUSUM on the second half (recent readings)
    for val in arr[len(arr)//2:]:
        dev    = val - baseline
        S_high = max(0, S_high + dev - slack)
        S_low  = max(0, S_low  - dev - slack)

    drift_detected = (S_high > threshold) or (S_low > threshold)
    direction      = "upward" if S_high > threshold else "downward" if S_low > threshold else "none"

    drift_since = s["drift_since"]
    if drift_detected and not drift_since:
        drift_since = datetime.now().strftime("%Y-%m-%d %H:%M")
    elif not drift_detected:
        drift_since = None

    state[sensor] = {
        "S_high":      round(S_high, 4),
        "S_low":       round(S_low, 4),
        "baseline":    round(baseline, 4),
        "std":         round(std, 4),
        "drift_since": drift_since,
    }
    save_drift_state(state)

    return {
        "drift":       drift_detected,
        "direction":   direction,
        "S_high":      round(S_high, 4),
        "S_low":       round(S_low, 4),
        "baseline":    round(baseline, 4),
        "threshold":   round(threshold, 4),
        "drift_since": drift_since,
        "status":      "drift_detected" if drift_detected else "stable",
    }