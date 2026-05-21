"""
WATER QUALITY INDEX CALCULATOR — 4-SENSOR VERSION
==================================================
Uses only parameters your sensors actually measure:
  - pH
  - Turbidity (NTU)
  - TDS / Solids (ppm)
  - Temperature (°C)

Formula: Weighted Arithmetic WQI (WHO/BIS standard method)
Each parameter gets a sub-index (0-100) based on how far it
is from the ideal value, weighted by importance.

Replaces the old wqi_calculator.py which only used 4 params
with rough estimates and a non-standard 0-300 scale.
This version uses the standard 0-100 WQI scale.
"""

def calculate_wqi(readings: dict) -> dict:
    """
    Parameters
    ----------
    readings : dict
        Keys: ph, turbidity (or turbidity_ntu),
              tds (or solids), temperature (optional)

    Returns
    -------
    dict with:
        wqi        : float  — 0 to 100+ (standard WQI scale)
        category   : str    — Excellent / Good / Poor / Very Poor / Unsuitable
        color      : str    — for UI display
        breakdown  : dict   — per-parameter sub-index scores
    """

    # ── Extract sensor readings ───────────────────────────────
    ph          = float(readings.get("ph",          7.0))
    turbidity   = float(readings.get("turbidity",
                         readings.get("turbidity_ntu", 1.0)))
    tds         = float(readings.get("tds",
                         readings.get("solids",      300.0)))
    temperature = readings.get("temperature", None)
    if temperature is not None:
        temperature = float(temperature)

    # ── WHO/BIS standards ─────────────────────────────────────
    # Si  = permissible limit
    # Vio = ideal value (what perfectly clean water looks like)
    # Wi  = unit weight (importance — higher Si = less dangerous = lower weight)
    #
    # pH:          ideal 7.0,  limit 8.5  — critical for chemistry
    # Turbidity:   ideal 0,    limit 5    — most visible indicator
    # TDS:         ideal 0,    limit 500  — dissolved solids
    # Temperature: ideal 25,   limit 35   — biological effects

    params = {
        "ph": {
            "value": ph,
            "Si":    8.5,
            "Vio":   7.0,
            "label": "pH"
        },
        "turbidity": {
            "value": turbidity,
            "Si":    5.0,
            "Vio":   0.0,
            "label": "Turbidity (NTU)"
        },
        "tds": {
            "value": tds,
            "Si":    500.0,
            "Vio":   0.0,
            "label": "TDS (ppm)"
        },
    }

    # Add temperature only if sensor provided it
    if temperature is not None:
        params["temperature"] = {
            "value": temperature,
            "Si":    35.0,
            "Vio":   25.0,
            "label": "Temperature (°C)"
        }

    # ── Calculate K (proportionality constant) ────────────────
    # K = 1 / sum(1/Si) — ensures weights sum to 1
    K = 1.0 / sum(1.0 / p["Si"] for p in params.values())

    # ── Calculate sub-indices and weighted sum ─────────────────
    wqi_sum      = 0.0
    weights_sum  = 0.0
    breakdown    = {}

    for key, p in params.items():
        Si  = p["Si"]
        Vio = p["Vio"]
        val = p["value"]

        # Unit weight
        Wi = K / Si

        # Sub-index: how far is this value from ideal, relative to limit
        # qi = 100 * (Vi - Vio) / (Si - Vio)
        # pH needs special handling — both too low and too high are bad
        if key == "ph":
            # Distance from ideal (7.0) normalized to limit distance (8.5-7.0=1.5)
            qi = 100.0 * abs(val - Vio) / abs(Si - Vio)
        else:
            try:
                qi = 100.0 * (val - Vio) / (Si - Vio)
            except ZeroDivisionError:
                qi = 0.0

        qi = max(0.0, qi)   # cannot be negative

        wqi_sum     += qi * Wi
        weights_sum += Wi
        breakdown[p["label"]] = round(qi, 1)

    # ── Final WQI score ───────────────────────────────────────
    wqi = round(wqi_sum / weights_sum, 2) if weights_sum > 0 else 0.0

    # ── Categorize ────────────────────────────────────────────
    # Standard WHO WQI scale (0-100+)
    if wqi < 25:
        category = "Excellent"
        color    = "blue"
    elif wqi < 50:
        category = "Good"
        color    = "green"
    elif wqi < 75:
        category = "Poor"
        color    = "orange"
    elif wqi < 100:
        category = "Very Poor"
        color    = "red"
    else:
        category = "Unsuitable for Drinking"
        color    = "darkred"

    # ── Which parameters are driving the score up ─────────────
    flagged = []
    if abs(ph - 7.0) > 1.0:
        direction = "acidic" if ph < 7.0 else "alkaline"
        flagged.append(f"pH {ph:.1f} is {direction}")
    if turbidity > 5:
        flagged.append(f"Turbidity {turbidity:.1f} NTU exceeds limit")
    elif turbidity > 3:
        flagged.append(f"Turbidity {turbidity:.1f} NTU is elevated")
    if tds > 500:
        flagged.append(f"TDS {tds:.0f} ppm exceeds WHO guideline")
    if temperature is not None and temperature > 30:
        flagged.append(f"Temperature {temperature:.1f}°C is high")

    return {
        "wqi":       wqi,
        "category":  category,
        "color":     color,
        "breakdown": breakdown,
        "flagged":   flagged if flagged else ["All parameters within acceptable range"],
    }


# ══════════════════════════════════════════════════════════
# DEMO — python wqi_calculator.py
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":

    samples = [
        ("Clean tap water",    {"ph": 7.2, "turbidity": 1.0, "tds": 200, "temperature": 22}),
        ("Borderline",         {"ph": 7.9, "turbidity": 4.5, "tds": 490, "temperature": 28}),
        ("Contaminated",       {"ph": 5.1, "turbidity": 9.0, "tds": 800, "temperature": 33}),
        ("No temperature",     {"ph": 7.1, "turbidity": 2.3, "tds": 310}),
    ]

    for name, data in samples:
        r = calculate_wqi(data)
        print(f"{name}")
        print(f"  WQI: {r['wqi']}  —  {r['category']}")
        print(f"  Breakdown: {r['breakdown']}")
        for f in r['flagged']:
            print(f"  • {f}")
        print()