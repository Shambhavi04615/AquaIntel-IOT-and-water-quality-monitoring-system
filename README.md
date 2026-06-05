# 💧 AquaIntel — IoT Smart Water Quality Monitoring System

> JJM Focused Smart Surveillance & Early Warning Platform  
> Built for **Jal Jeevan Mission (JJM)** | Developed under **Yantrikisoft**

---

## 🌐 Overview

AquaIntel is a real-time IoT + Machine Learning platform for continuous 
water quality monitoring. It connects physical sensors deployed at rural 
water sources to an intelligent dashboard that detects contamination, 
predicts risks, and recommends treatment — replacing slow manual FTK 
testing with 24/7 automated surveillance.

---

## 🚀 Features

- 📡 **Live IoT Monitoring** — Real-time sensor data via ThingSpeak
- 🧠 **3 Parallel ML Models** — Safety classification, anomaly detection, pollution cause analysis
- 💧 **Dual WQI System** — 4-sensor live WQI + 7-parameter WHO WQI
- 🔔 **3-Tier Alert Engine** — Threshold, anomaly, and predictive early warnings
- 🔬 **CUSUM Drift Detection** — Statistical sensor calibration monitoring
- 🌍 **Geo Source Inference** — Identifies likely water source type
- 📷 **AI Vision Analysis** — Groq LLaMA 4 Scout for image-based water assessment
- 🧪 **Manual Test Mode** — Hypothetical scenario testing with sliders

---

## 🏗️ Project Structure
AquaIntel/
├── app.py                        # Home page + sidebar + navigation
├── pages/
│   ├── 1_Live_Dashboard.py       # Real-time sensor cards + ML verdict
│   ├── 2_Trends_History.py       # Historical charts + alert history
│   ├── 3_ML_Prediction_Detail.py # Deep dive into all model outputs
│   ├── 4_Sensor_Status.py        # Connectivity + drift detection
│   ├── 5_Manual_Test.py          # Manual parameter testing
│   └── 6_Visual_Analysis.py      # Groq AI vision analysis
├── utils/
│   ├── thingspeak.py             # IoT data fetching + caching
│   ├── ml_predict.py             # Central ML orchestration
│   ├── wqi_calculator.py         # 4-sensor WQI formula
│   ├── alert_engine.py           # Alert generation + persistence
│   └── drift_detector.py         # CUSUM sensor drift detection
├── data/
│   ├── alerts.json               # Persisted alert history
│   └── sensor_cache.json         # Last known sensor reading
├── WQMS/
│   ├── water_quality_model.pkl   # Extra Trees safety classifier
│   └── anomaly_model.pkl         # Isolation Forest anomaly detector
├── Water_Quality_Model/
│   ├── pollution_cause_rf.pkl    # Random Forest pollution classifier
│   ├── water_quality_model.pkl   # Full 9-param safety model
│   └── geo_source.py             # Geo source identifier
├── requirements.txt
└── README.md

---

## 🤖 ML Models

| Model | Algorithm | Inputs | Output |
|---|---|---|---|
| Safety Classifier | Extra Trees Stacking Ensemble | pH, Turbidity, TDS | SAFE / NOT SAFE + confidence |
| Anomaly Detector | Isolation Forest | pH, Turbidity, TDS | Normal / Anomaly + score |
| Pollution Analyzer | Random Forest (100 trees) | 8 parameters | Severity 0-4 + causes + treatment |
| WQI Calculator | WHO Weighted Arithmetic | 4-7 parameters | Score 0-100+ + category |
| Drift Detector | CUSUM Statistical Test | 500 historical readings | Stable / Recalibration needed |
| Geo Source ID | Rule-based Heuristic | 6 parameters | Source type + confidence |

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- Git

### Install Dependencies

```bash
git clone https://github.com/Shambhavi04615/AquaIntel-IOT-and-water-quality-monitoring-system
cd aquaguard-water-monitoring
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run app.py
```

### Configure ThingSpeak

Enter your ThingSpeak Channel ID and API Key in the sidebar of the app.
Default channel used during development: `3326582`

---

## 📡 Sensor Configuration

| ThingSpeak Field | Parameter | Status | WHO Limit |
|---|---|---|---|
| field1 | Turbidity | 🟢 Live | ≤ 5 NTU |
| field2 | pH | ⚪ Planned | 6.5 – 8.5 |
| field3 | TDS | ⚪ Planned | ≤ 500 ppm |
| field4 | Temperature | ⚪ Planned | ≤ 35 °C |

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| ML Models | scikit-learn, XGBoost, imbalanced-learn |
| IoT Platform | ThingSpeak |
| AI Vision | Groq API + LLaMA 4 Scout |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Model Persistence | Joblib |

---

## 🏢 Credits

- Developed under **Yantrikisoft**
- Aligned with **Jal Jeevan Mission (JJM)** — Government of India
- Prediction accuracy: **83%** on 3-sensor constrained model

---

## 📄 License

This project is proprietary and developed for Yantrikisoft.  
Not for redistribution without permission.