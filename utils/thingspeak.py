# utils/thingspeak.py

import requests
import json
import os
from datetime import datetime

CACHE_FILE = "data/sensor_cache.json"

# Default values used when a sensor field is missing or offline.
# Only turbidity is currently live — the rest fall back here.
DEFAULT_VALUES = {
    "turbidity":   3.9,
    "ph":          7.0,
    "tds":         300.0,
    "temperature": 25.0,
}


# ─────────────────────────────────────────────
# 🔹 Fetch Latest Reading from ThingSpeak
# ThingSpeak field mapping (match your channel):
#   field1 → turbidity
#   field2 → ph         (add when sensor ready)
#   field3 → tds        (add when sensor ready)
#   field4 → temperature(add when sensor ready)
# ─────────────────────────────────────────────
def fetch_latest(channel_id: str, api_key: str) -> dict:
    try:
        url = (
            f"https://api.thingspeak.com/channels/{channel_id}"
            f"/feeds/last.json?api_key={api_key}"
        )
        response = requests.get(url, timeout=5)

        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}")

        data = response.json()

        def safe_float(val, default):
            try:
                return float(val) if val not in (None, "", "null") else default
            except (TypeError, ValueError):
                return default

        result = {
            "turbidity":   safe_float(data.get("field1"), DEFAULT_VALUES["turbidity"]),
            "ph":          safe_float(data.get("field2"), DEFAULT_VALUES["ph"]),
            "tds":         safe_float(data.get("field3"), DEFAULT_VALUES["tds"]),
            "temperature": safe_float(data.get("field4"), DEFAULT_VALUES["temperature"]),
            "timestamp":   data.get("created_at", datetime.now().isoformat()),
            "source":      "thingspeak",
        }

        save_cache(result)
        return result

    except Exception as e:
        print(f"[ThingSpeak] Fetch failed: {e} — using cache")
        return load_cache()


# ─────────────────────────────────────────────
# 🔹 Fetch Historical Data (for trend graphs)
# ─────────────────────────────────────────────
def fetch_history(channel_id: str, api_key: str, results: int = 50) -> list:
    try:
        url = (
            f"https://api.thingspeak.com/channels/{channel_id}"
            f"/feeds.json?api_key={api_key}&results={results}"
        )
        response = requests.get(url, timeout=5)

        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}")

        feeds = response.json().get("feeds", [])

        def sf(val, default):
            try:
                return float(val) if val not in (None, "", "null") else default
            except (TypeError, ValueError):
                return default

        history = []
        for entry in feeds:
            history.append({
                "time":        entry.get("created_at"),
                "turbidity":   sf(entry.get("field1"), DEFAULT_VALUES["turbidity"]),
                "ph":          sf(entry.get("field2"), DEFAULT_VALUES["ph"]),
                "tds":         sf(entry.get("field3"), DEFAULT_VALUES["tds"]),
                "temperature": sf(entry.get("field4"), DEFAULT_VALUES["temperature"]),
            })

        return history

    except Exception as e:
        print(f"[ThingSpeak] History fetch failed: {e}")
        return []


# ─────────────────────────────────────────────
# 🔹 Cache — fallback when ThingSpeak is down
# ─────────────────────────────────────────────
def save_cache(data: dict):
    try:
        os.makedirs("data", exist_ok=True)
        payload = {**data, "cached_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        with open(CACHE_FILE, "w") as f:
            json.dump(payload, f, indent=2)
    except Exception as e:
        print(f"[Cache] Save failed: {e}")


def load_cache() -> dict:
    try:
        if not os.path.exists(CACHE_FILE):
            return {**DEFAULT_VALUES, "source": "defaults", "timestamp": None}
        with open(CACHE_FILE, "r") as f:
            data = json.load(f)
        data["source"] = "cache"
        return data
    except Exception as e:
        print(f"[Cache] Load failed: {e}")
        return {**DEFAULT_VALUES, "source": "defaults", "timestamp": None}