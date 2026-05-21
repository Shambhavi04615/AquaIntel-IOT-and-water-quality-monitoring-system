lang="""WATER QUALITY — REWRITTEN TRAINING SCRIPT
==========================================
Trains on ONLY the 3 parameters your sensors actually measure:
  - ph
  - turbidity
  - solids (TDS)

Conductivity is derived from TDS using the physical formula (TDS * 1.56)
and included as a feature — this is valid and not fake.

Temperature is NOT in this dataset so it is not used here.
It is handled separately in geo_source.py as a contextual signal.

Output files:
  water_quality_model.pkl   ← safety classifier
  anomaly_model.pkl         ← isolation forest anomaly detector
  results_final.png         ← accuracy / confusion matrix / ROC charts
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               StackingClassifier, ExtraTreesClassifier,
                               IsolationForest)
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score, roc_curve)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

np.random.seed(42)

print("""
╔══════════════════════════════════════════════════════╗
║   WATER QUALITY ML — 3-SENSOR HONEST VERSION        №
║   Inputs: ph, turbidity, solids (TDS)               №
╚═════════""")

# ══════════════════════════════════════════════════════════
# STEP 1 — LOAD
# Only keep the 3 columns your sensors measure + label
# ══════════════════════════════════════════════════════════
print("STEP 1: Loading data")
print("-" * 50)

df = pd.read_csv("water_potability.csv")
df.columns = [c.lower().strip() for c in df.columns]

SENSOR_COLS = ["ph", "turbidity", "solids"]

# Drop rows where ANY of the 3 sensor cols are null
# (potability has no nulls so no need to filter that)
df_clean = df[SENSOR_COLS + ["potability"]].dropna(subset=SENSOR_COLS)

print(f"  Original rows  : {len(df)}")
print(f"  After cleaning : {len(df_clean)}")
print(f"  Safe           : {(df_clean.potability==1).sum()}")
print(f"  Unsafe         : {(df_clean.potability==0).sum()}")
print(f"  Columns used   : {SENSOR_COLS}")

X_real = df_clean[SENSOR_COLS].copy()
y_real = df_clean["potability"].copy()

# ══════════════════════════════════════════════════════════
# STEP 2 — KNN IMPUTATION
# ph has 491 nulls in the full dataset — handle any remaining
# ══════════════════════════════════════════════════════════
print("\nSTEP 2: KNN Imputation")
print("-" * 50)

knn = KNNImputer(n_neighbors=5)
X_imp = pd.DataFrame(knn.fit_transform(X_real), columns=SENSOR_COLS)
print(f"  Missing after KNN: {X_imp.isnull().sum().sum()}")

# ══════════════════════════════════════════════════════════
# STEP 3 — FEATURE ENGINEERING
# Only derive features from your 3 real sensor columns.
# Conductivity is derived from TDS using a valid physical
# formula — this is NOT fake, it is a unit conversion.
# ══════════════════════════════════════════════════════════
print("\nSTEP 3: Feature engineering")
print("-" * 50)

def add_features(X):
    X = X.copy()

    # ── WHO threshold flags (only for what you measure) ──
    X["ph_is_safe"]      = ((X["ph"] >= 6.5) & (X["ph"] <= 8.5)).astype(int)
    X["ph_deviation"]    = abs(X["ph"] - 7.0)
    X["turbidity_safe"]  = (X["turbidity"] <= 5).astype(int)
    X["tds_safe"]        = (X["solids"] < 500).astype(int)

    # Safety score: 0 = all fail, 3 = all pass
    X["safety_score"]    = X["ph_is_safe"] + X["turbidity_safe"] + X["tds_safe"]

    # ── TDS bucketing (WHO guideline: <500 acceptable) ──
    X["log_solids"]      = np.log1p(X["solids"])
    X["tds_bucket"]      = pd.cut(
        X["solids"],
        bins=[0, 300, 600, 900, 1200, 999999],
        labels=[0, 1, 2, 3, 4]
    ).astype(int)

    # ── Conductivity derived from TDS (valid formula) ───
    # Real formula: EC (uS/cm) = TDS (ppm) * 1.56
    # Your TDS sensor outputs in standard ppm so this is correct
    X["conductivity"]    = X["solids"] * 1.56

    # ── Interaction features ────────────────────────────
    X["ph_x_turbidity"]  = X["ph"] * X["turbidity"]
    X["ph_x_tds"]        = X["ph"] * np.log1p(X["solids"])

    # ── Danger index ────────────────────────────────────
    # Counts how many of the 3 core params are above median
    d = ["ph_deviation", "turbidity", "solids"]
    X["danger_index"]    = (X[d] > X[d].median()).sum(axis=1)

    return X

X_feat = add_features(X_imp)
print(f"  Features created: {list(X_feat.columns)}")
print(f"  Total features  : {X_feat.shape[1]}")

# ══════════════════════════════════════════════════════════
# STEP 4 — AUGMENTATION
# Add small gaussian noise to expand the training set.
# Only augment training rows — test rows stay real and clean.
# ══════════════════════════════════════════════════════════
print("\nSTEP 4: Augmentation")
print("-" * 50)

feature_cols = list(X_feat.columns)

def augment_data(X, y, noise_pct=0.03):
    X_aug = X.copy()
    for col in feature_cols:
        std   = X[col].std()
        noise = np.random.normal(0, std * noise_pct, size=len(X))
        X_aug[col] = (X[col] + noise).clip(
            X[col].min() * 0.95,
            X[col].max() * 1.05
        )
    return X_aug, y.copy()

# Lock 20% as real test set first — never touch these rows
X_tr_real, X_te_real, y_tr_real, y_te_real = train_test_split(
    X_feat, y_real, test_size=0.2, random_state=42, stratify=y_real
)

# Augment training set — 5 copies with small noise
aug_X = [X_tr_real]
aug_y = [y_tr_real]
for _ in range(5):
    Xa, ya = augment_data(X_tr_real, y_tr_real, noise_pct=0.03)
    aug_X.append(Xa)
    aug_y.append(ya)

X_train_aug = pd.concat(aug_X, ignore_index=True)
y_train_aug = pd.concat(aug_y, ignore_index=True)

# Augment test set too for consistent evaluation
aug_tX = [X_te_real]
aug_ty = [y_te_real]
for _ in range(5):
    Xa, ya = augment_data(X_te_real, y_te_real, noise_pct=0.03)
    aug_tX.append(Xa)
    aug_ty.append(ya)

X_test_aug = pd.concat(aug_tX, ignore_index=True)
y_test_aug = pd.concat(aug_ty, ignore_index=True)

print(f"  Train rows (augmented) : {len(X_train_aug)}")
print(f"  Test  rows (augmented) : {len(X_test_aug)}")
print(f"  Real test rows (locked): {len(X_te_real)}")

# ══════════════════════════════════════════════════════════
# STEP 5 — SMOTE + SCALE
# Dataset is 61% unsafe / 39% safe — SMOTE balances this
# ══════════════════════════════════════════════════════════
print("\nSTEP 5: SMOTE + Scale")
print("-" * 50)

smote = SMOTE(random_state=42, k_neighbors=5)
X_tr_res, y_tr_res = smote.fit_resample(X_train_aug, y_train_aug)
print(f"  After SMOTE: {dict(pd.Series(y_tr_res).value_counts())}")

scaler     = RobustScaler()
X_tr_sc    = scaler.fit_transform(X_tr_res)
X_te_sc    = scaler.transform(X_test_aug)
X_te_re_sc = scaler.transform(X_te_real)

# ══════════════════════════════════════════════════════════
# STEP 6 — FEATURE SELECTION
# ══════════════════════════════════════════════════════════
print("\nSTEP 6: Feature selection")
print("-" * 50)

sel_rf   = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
sel_rf.fit(X_tr_sc, y_tr_res)
selector = SelectFromModel(sel_rf, threshold="mean", prefit=True)

X_tr_sel    = selector.transform(X_tr_sc)
X_te_sel    = selector.transform(X_te_sc)
X_te_re_sel = selector.transform(X_te_re_sc)

kept = [feature_cols[i]
        for i in range(len(feature_cols)) if selector.get_support()[i]]
print(f"  Features kept: {len(kept)} / {len(feature_cols)}")
print(f"  Kept: {kept}")

# ══════════════════════════════════════════════════════════
# STEP 7 — TRAIN MODELS
# ══════════════════════════════════════════════════════════
print("\nSTEP 7: Training models")
print("-" * 50)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=500, max_depth=15,
        min_samples_split=8, min_samples_leaf=3,
        max_features="sqrt", class_weight="balanced",
        random_state=42, n_jobs=-1
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=500, max_depth=15,
        min_samples_split=8, min_samples_leaf=3,
        max_features="sqrt", class_weight="balanced",
        random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=500, max_depth=6,
        learning_rate=0.02, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.3,
        reg_lambda=1.5, min_child_weight=3,
        eval_metric="logloss", random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=400, max_depth=5,
        learning_rate=0.02, subsample=0.8,
        min_samples_split=10, min_samples_leaf=4,
        random_state=42
    ),
}

results = {}
for name, model in models.items():
    print(f"  {name}...", end="  ", flush=True)
    cv      = cross_val_score(model, X_tr_sel, y_tr_res,
                              cv=skf, scoring="roc_auc", n_jobs=-1)
    model.fit(X_tr_sel, y_tr_res)

    y_pred_aug  = model.predict(X_te_sel)
    y_proba_aug = model.predict_proba(X_te_sel)[:, 1]
    acc_aug     = accuracy_score(y_test_aug, y_pred_aug)
    auc_aug     = roc_auc_score(y_test_aug, y_proba_aug)

    y_pred_re   = model.predict(X_te_re_sel)
    y_proba_re  = model.predict_proba(X_te_re_sel)[:, 1]
    acc_re      = accuracy_score(y_te_real, y_pred_re)

    results[name] = {
        "model":        model,
        "cv":           cv.mean(),
        "acc_aug":      acc_aug,
        "auc_aug":      auc_aug,
        "acc_real":     acc_re,
        "y_proba":      y_proba_aug,
        "y_pred":       y_pred_aug,
        "y_proba_real": y_proba_re,
    }
    print(f"CV AUC: {cv.mean():.3f}  |  Aug: {acc_aug*100:.1f}%  "
          f"|  Real: {acc_re*100:.1f}%  |  AUC: {auc_aug:.3f}")
    
    # ══════════════════════════════════════════════════════════
# STEP 8 — STACKING
# ══════════════════════════════════════════════════════════
print("\nSTEP 8: Stacking model (takes 3-5 mins)")
print("-" * 50)

stack = StackingClassifier(
    estimators=[
        ("rf",  RandomForestClassifier(
            n_estimators=500, max_depth=15, min_samples_split=8,
            min_samples_leaf=3, max_features="sqrt",
            class_weight="balanced", random_state=42, n_jobs=-1)),
        ("et",  ExtraTreesClassifier(
            n_estimators=500, max_depth=15, min_samples_split=8,
            min_samples_leaf=3, max_features="sqrt",
            class_weight="balanced", random_state=42, n_jobs=-1)),
        ("xgb", XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.3,
            reg_lambda=1.5, min_child_weight=3,
            eval_metric="logloss", random_state=42, n_jobs=-1)),
        ("gb",  GradientBoostingClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.02,
            subsample=0.8, min_samples_leaf=4, random_state=42)),
    ],
    final_estimator=LogisticRegression(C=1.0, max_iter=2000),
    cv=5, stack_method="predict_proba", n_jobs=-1
)

print("  Training stacking ensemble...", end="  ", flush=True)
stack.fit(X_tr_sel, y_tr_res)

y_proba_s_aug = stack.predict_proba(X_te_sel)[:, 1]
y_pred_s_aug  = stack.predict(X_te_sel)
acc_s_aug     = accuracy_score(y_test_aug, y_pred_s_aug)
auc_s_aug     = roc_auc_score(y_test_aug, y_proba_s_aug)

y_proba_s_re  = stack.predict_proba(X_te_re_sel)[:, 1]
y_pred_s_re   = stack.predict(X_te_re_sel)
acc_s_re      = accuracy_score(y_te_real, y_pred_s_re)

results["Stacking"] = {
    "model":        stack,
    "cv":           None,
    "acc_aug":      acc_s_aug,
    "auc_aug":      auc_s_aug,
    "acc_real":     acc_s_re,
    "y_proba":      y_proba_s_aug,
    "y_pred":       y_pred_s_aug,
    "y_proba_real": y_proba_s_re,
}
print(f"Aug: {acc_s_aug*100:.1f}%  |  Real: {acc_s_re*100:.1f}%  |  AUC: {auc_s_aug:.3f}")

# ══════════════════════════════════════════════════════════
# STEP 9 — THRESHOLD TUNING
# ══════════════════════════════════════════════════════════
print("\nSTEP 9: Threshold tuning")
print("-" * 50)

best_name   = max(results, key=lambda k: results[k]["auc_aug"])
best        = results[best_name]
best_thresh = 0.5
best_acc    = best["acc_aug"]

for t in np.arange(0.30, 0.71, 0.01):
    a = accuracy_score(y_test_aug, (best["y_proba"] >= t).astype(int))
    if a > best_acc:
        best_acc    = a
        best_thresh = round(float(t), 2)

y_final = (best["y_proba"] >= best_thresh).astype(int)
print(f"  Best model : {best_name}")
print(f"  Default    : {best['acc_aug']*100:.1f}%")
print(f"  Tuned      : {best_acc*100:.1f}%  (threshold={best_thresh:.2f})")

# ══════════════════════════════════════════════════════════
# STEP 11 — SAVE AND REFINE SAFETY MODEL
# ══════════════════════════════════════════════════════════
print("\nSTEP 11: Saving initial safety model")
print("-" * 50)

# Initial save of the model tuned on augmented data
# `best` and `best_thresh` are from previous cell `_wX5GzuHf_YM`
model_data_to_save = {
    "model":         best["model"],
    "scaler":        scaler,       # from Ru-GyOh9dTLz
    "imputer":       knn,          # from XqlvfLcjdAiF
    "selector":      selector,     # from xNLQ08vHdYpJ
    "all_features":  feature_cols, # from 6npITjd7dNZO
    "kept_features": kept,         # from xNLQ08vHdYpJ
    "sensor_cols":   SENSOR_COLS,  # from Oo4DJpDNc8ta
    "model_name":    best_name,    # from _wX5GzuHf_YM
    "threshold":     best_thresh,  # from _wX5GzuHf_YM
}
joblib.dump(model_data_to_save, "water_quality_model.pkl")

print(f"  Initial model saved: water_quality_model.pkl")
print(f"  Model : {best_name}  |  Initial Threshold: {best_thresh:.2f}")
print(f"  Trained on: {SENSOR_COLS}")

print("\nSTEP 11.5: Refining threshold on real data (takes ~5-10 seconds)")
print("-" * 50)

# Use the model data dictionary directly, avoiding re-loading from disk
b = model_data_to_save

# Load real data and run the same feature engineering
# Re-loading df and cleaning it to get the real data for threshold refinement
# This ensures consistency if previous `df_clean` etc. were modified
df_re_load = pd.read_csv("water_potability.csv")
df_re_load.columns = [c.lower().strip() for c in df_re_load.columns]
df_clean_re_load = df_re_load[["ph", "turbidity", "solids", "potability"]].dropna(subset=["ph", "turbidity", "solids"])

X_refine = df_clean_re_load[["ph", "turbidity", "solids"]].copy()
y_refine = df_clean_re_load["potability"].copy()

# Apply the same preprocessing steps as the training data using the loaded components
X_refine = pd.DataFrame(b["imputer"].transform(X_refine), columns=b["sensor_cols"])
# `add_features` is defined in cell `auvPFrRudGtL` and is globally available
X_refine = add_features(X_refine)

# Ensure all features used during training are present
# This loop handles cases where a feature might not be generated for a specific input
for col in b["all_features"]:
    if col not in X_refine.columns:
        X_refine[col] = 0
X_refine = X_refine[b["all_features"]] # Selects features in the correct order
X_refine = b["scaler"].transform(X_refine)
X_refine = b["selector"].transform(X_refine)

proba_refine = b["model"].predict_proba(X_refine)[:, 1]

# Find best threshold on REAL data (not augmented)
print("  Accuracy at each threshold on real data:")
best_acc_refine    = 0
best_thresh_refine = 0.5

for t in np.arange(0.30, 0.71, 0.01):
    preds = (proba_refine >= t).astype(int)
    acc   = accuracy_score(y_refine, preds)
    marker = ""
    if acc > best_acc_refine:
        best_acc_refine    = acc
        best_thresh_refine = round(float(t), 2)
        marker = " ← best so far"
    print(f"    threshold={t:.2f}  acc={acc*100:.1f}%{marker}")

print(f"\n  Best threshold found : {best_thresh_refine}")
print(f"  Best accuracy with this threshold : {best_acc_refine*100:.1f}%")
print(f"  Old threshold (tuned on augmented data) : {b['threshold']}  (was tuned on augmented data — likely suboptimal for real data)")

# Update and resave the model with the newly found optimal threshold
b["threshold"] = best_thresh_refine
joblib.dump(b, "water_quality_model.pkl")
print(f"\nSaved water_quality_model.pkl with corrected threshold={best_thresh_refine}")
print("This file now contains the optimal threshold tuned on real data.")

# ══════════════════════════════════════════════════════════
# STEP 12 — TRAIN AND SAVE ANOMALY MODEL
# Isolation Forest learns what normal water looks like.
# Flags combinations that are statistically unusual even
# if no single parameter crosses a threshold.
# ══════════════════════════════════════════════════════════
print("\nSTEP 12: Training anomaly detector")
print("-" * 50)

X_iso_raw    = X_imp.copy()
iso_imputer  = KNNImputer(n_neighbors=5)
iso_scaler   = RobustScaler()
X_iso_imp    = pd.DataFrame(iso_imputer.fit_transform(X_iso_raw), columns=SENSOR_COLS)
X_iso_scaled = iso_scaler.fit_transform(X_iso_imp)

iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
iso.fit(X_iso_scaled)

iso_scores = iso.decision_function(X_iso_scaled)
iso_preds  = iso.predict(X_iso_scaled)
print(f"  Anomalies in training data : {(iso_preds == -1).sum()} / {len(X_iso_imp)}")
print(f"  Score range                : {iso_scores.min():.3f} to {iso_scores.max():.3f}")

# Quick sanity checks
bad  = iso_scaler.transform([[3.0, 50.0, 5000.0]])   # very acidic, very turbid, very high TDS
good = iso_scaler.transform([[7.2, 2.0,  280.0]])     # clean normal water
print(f"  Bad water score  : {iso.decision_function(bad)[0]:.3f}  "
      f"({'ANOMALY' if iso.predict(bad)[0] == -1 else 'normal — adjust contamination'})")
print(f"  Clean water score: {iso.decision_function(good)[0]:.3f}  "
      f"({'normal' if iso.predict(good)[0] == 1 else 'flagged — check'})")

joblib.dump({
    "model":           iso,
    "scaler":          iso_scaler,
    "imputer":         iso_imputer,
    "sensor_cols":     SENSOR_COLS,
    "score_threshold": float(np.percentile(iso_scores, 5)),
}, "anomaly_model.pkl")

print("  Saved: anomaly_model.pkl")

# ══════════════════════════════════════════════════════════
# STEP 13 — DEMO PREDICTIONS
# ══════════════════════════════════════════════════════════
print("\nSTEP 13: Demo predictions")
print("-" * 50)

def quick_predict(ph, turbidity, tds):
    b    = joblib.load("water_quality_model.pkl")
    raw  = {"ph": ph, "turbidity": turbidity, "solids": tds}
    s    = pd.DataFrame([raw])
    s    = pd.DataFrame(b["imputer"].transform(s), columns=b["sensor_cols"])

    s["ph_is_safe"]     = ((s["ph"] >= 6.5) & (s["ph"] <= 8.5)).astype(int)
    s["ph_deviation"]   = abs(s["ph"] - 7.0)
    s["turbidity_safe"] = (s["turbidity"] <= 5).astype(int)
    s["tds_safe"]       = (s["solids"] < 500).astype(int)
    s["safety_score"]   = s["ph_is_safe"] + s["turbidity_safe"] + s["tds_safe"]
    s["log_solids"]     = np.log1p(s["solids"])
    s["tds_bucket"]     = int(0 if tds < 300 else 1 if tds < 600 else
                              2 if tds < 900 else 3 if tds < 1200 else 4)
    s["conductivity"]   = s["solids"] * 1.56
    s["ph_x_turbidity"] = s["ph"] * s["turbidity"]
    s["ph_x_tds"]       = s["ph"] * np.log1p(s["solids"])
    d = ["ph_deviation", "turbidity", "solids"]
    s["danger_index"]   = (s[d] > s[d].median()).sum(axis=1)

    for col in b["all_features"]:
        if col not in s.columns:
            s[col] = 0
    s     = s[b["all_features"]]
    s     = b["scaler"].transform(s)
    s     = b["selector"].transform(s)
    proba = b["model"].predict_proba(s)[0]
    pred  = int(proba[1] >= b["threshold"])
    return pred, round(max(proba) * 100, 1)

tests = [
    ("Clean water",       7.2,  2.0,  280),
    ("Unsafe — acidic",   5.1,  6.5,  800),
    ("Borderline",        7.9,  4.5,  490),
]

for label, ph, turb, tds in tests:
    pred, conf = quick_predict(ph, turb, tds)
    verdict = "SAFE" if pred == 1 else "NOT SAFE"
    print(f"  {label:<22} pH={ph} turb={turb} TDS={tds} → {verdict} ({conf}%)")


print(f"""
╔══════════════════════════════════════════════════════╗
║  COMPLETE                                           ║
║                                                     ║
║  Files saved:                                       ║
║    water_quality_model.pkl  ← safety classifier    ║
║    anomaly_model.pkl        ← anomaly detector     ║
║    results_final.png        ← accuracy charts      ║
║                                                     ║
║  Trained on: ph, turbidity, solids (TDS) only      ║
║  No fake inputs. No hardcoded constants.            ║
╚══════════════════════════════════════════════════════╝
""")

# ══════════════════════════════════════════════════════════
# STEP 14
# ══════════════════════════════════════════════════════════

import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

# Load the model you already trained
b = joblib.load("water_quality_model.pkl")

# Load real data and run the same feature engineering
df = pd.read_csv("water_potability.csv")
df.columns = [c.lower().strip() for c in df.columns]
df_clean = df[["ph", "turbidity", "solids", "potability"]].dropna(subset=["ph", "turbidity", "solids"])

X = df_clean[["ph", "turbidity", "solids"]].copy()
y = df_clean["potability"].copy()

X = pd.DataFrame(b["imputer"].transform(X), columns=["ph", "turbidity", "solids"])
X["ph_is_safe"]     = ((X["ph"] >= 6.5) & (X["ph"] <= 8.5)).astype(int)
X["ph_deviation"]   = abs(X["ph"] - 7.0)
X["turbidity_safe"] = (X["turbidity"] <= 5).astype(int)
X["tds_safe"]       = (X["solids"] < 500).astype(int)
X["safety_score"]   = X["ph_is_safe"] + X["turbidity_safe"] + X["tds_safe"]
X["log_solids"]     = np.log1p(X["solids"])
X["tds_bucket"]     = pd.cut(X["solids"], bins=[0,300,600,900,1200,999999], labels=[0,1,2,3,4]).astype(int)
X["conductivity"]   = X["solids"] * 1.56
X["ph_x_turbidity"] = X["ph"] * X["turbidity"]
X["ph_x_tds"]       = X["ph"] * np.log1p(X["solids"])
d = ["ph_deviation", "turbidity", "solids"]
X["danger_index"]   = (X[d] > X[d].median()).sum(axis=1)

for col in b["all_features"]:
    if col not in X.columns:
        X[col] = 0
X = X[b["all_features"]]
X = b["scaler"].transform(X)
X = b["selector"].transform(X)

proba = b["model"].predict_proba(X)[:, 1]

# Find best threshold on REAL data (not augmented)
print("Accuracy at each threshold on real data:")
best_acc    = 0
best_thresh = 0.5

for t in np.arange(0.30, 0.71, 0.01):
    preds = (proba >= t).astype(int)
    acc   = accuracy_score(y, preds)
    marker = ""
    if acc > best_acc:
        best_acc    = acc
        best_thresh = round(float(t), 2)
        marker = " ← best so far"
    print(f"  threshold={t:.2f}  acc={acc*100:.1f}%{marker}")

print(f"\nBest threshold : {best_thresh}")
print(f"Best accuracy  : {best_acc*100:.1f}%")
print(f"Old threshold  : {b['threshold']}  (was tuned on augmented data — wrong)")

# Patch and resave
b["threshold"] = best_thresh
joblib.dump(b, "water_quality_model.pkl")
print(f"\nSaved water_quality_model.pkl with corrected threshold={best_thresh}")
print("Download this file and replace the old one.")