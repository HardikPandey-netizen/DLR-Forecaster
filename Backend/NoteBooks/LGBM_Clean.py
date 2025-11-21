import os
import glob
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from datetime import timedelta
from sklearn.metrics import mean_squared_error
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

# --- CONFIGURATION ---
SEED = 42
CLEAN_DIR = "../Dataset/Clean data"         # directory with Train_data.csv and Test_data.csv
ATTACKED_DIR = "../Dataset/Attacked data"   # directory with FGSM/ BIM subfolders
FEATURES_BASE = ["temp", "Wind1", "WinDir", "GHI"]
TARGET = "Ampacity"
HORIZONS = {"24h": 24, "1m": 720, "3m": 2160, "6m": 4320}
MODEL_SAVE_PATH = "../Models/lgbm_clean.joblib"
META_SAVE_PATH = "../Models/lgbm_clean_metadata.txt"

# --- HELPER FUNCTIONS ---
def load_csv(fp):
    return pd.read_csv(fp, parse_dates=["datetime"])

def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

def mape(y_true, y_pred):
    y = np.array(y_true, dtype=float)
    y = np.where(np.abs(y) < 1e-6, 1e-6, y)
    return np.mean(np.abs((y - y_pred) / y)) * 100.0

def safe_merge_test(base_df, att_df):
    """
    If attacked file contains full rows (same length), return that.
    Else merge attacked temp by datetime or replace temp by position.
    """
    if (TARGET in att_df.columns) and (len(att_df) == len(base_df)):
        return att_df.copy()
    out = base_df.copy()
    if "temp" not in att_df.columns:
        raise ValueError(f"Attacked file has no 'temp' column.")
    if "datetime" in att_df.columns:
        # Try merging on datetime
        merged = pd.merge(out.drop(columns=["temp"]), att_df[["datetime", "temp"]], on="datetime", how="left")
        # Fill missing temps with original if any
        merged["temp"] = merged["temp"].fillna(out["temp"].values)
        out = merged
    else:
        # Fallback: replace first N temps
        out["temp"] = att_df["temp"].values[: len(out)]
    return out

# --- FEATURE ENGINEERING (Matches CatBoost Notebook) ---
def add_time_features(df):
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["dayofyear"] = df["datetime"].dt.dayofyear
    # cyclical encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    return df

def encode_winddir(df):
    # Wind direction in degrees -> convert to rad then sin/cos to capture vector effect
    df = df.copy()
    df["WinDir"] = pd.to_numeric(df["WinDir"], errors="coerce").fillna(0.0)
    rad = np.deg2rad(df["WinDir"].values)
    df["winddir_sin"] = np.sin(rad)
    df["winddir_cos"] = np.cos(rad)
    return df

def add_lag_rolling_features(df, cols=["temp", "Wind1", "GHI"]):
    df = df.copy()
    for col in cols:
        # lags
        df[f"{col}_lag1"] = df[col].shift(1)
        df[f"{col}_lag24"] = df[col].shift(24)
        df[f"{col}_lag168"] = df[col].shift(168)
        # rolling
        df[f"{col}_rmean3"] = df[col].rolling(window=3, min_periods=1).mean()
        df[f"{col}_rmean24"] = df[col].rolling(window=24, min_periods=1).mean()
        df[f"{col}_rstd24"] = df[col].rolling(window=24, min_periods=1).std().fillna(0.0)
    # interactions
    df["temp_x_wind"] = df["temp"] * df["Wind1"]
    df["ghi_x_hour"] = df["GHI"] * df["hour_sin"]
    return df

def preprocess_all(df):
    df = df.sort_values("datetime").reset_index(drop=True)
    df = add_time_features(df)
    df = encode_winddir(df)
    df = add_lag_rolling_features(df, cols=["temp", "Wind1", "GHI"])
    # drop rows with NaNs caused by lagging at the top
    df = df.dropna().reset_index(drop=True)
    return df

# --- 1. LOAD AND PREPROCESS DATA ---
train_fp = os.path.join(CLEAN_DIR, "Train_data.csv")
test_fp = os.path.join(CLEAN_DIR, "Test_data.csv")

print(f"Loading data from:\n Train: {train_fp}\n Test: {test_fp}")
train_raw = load_csv(train_fp)
test_raw = load_csv(test_fp)
print(f"Loaded train {len(train_raw)} rows, test {len(test_raw)} rows")

train_pre = preprocess_all(train_raw)
test_pre = preprocess_all(test_raw)
print(f"After preprocessing: train {len(train_pre)} rows, test {len(test_pre)} rows")

# Define features
excluded = {"datetime", TARGET}
features = [c for c in train_pre.columns if c not in excluded]
print(f"Feature count: {len(features)}")

# Temporal Split (Last 15% for validation)
train_pre = train_pre.sort_values("datetime").reset_index(drop=True)
n_train = len(train_pre)
val_start_index = int(n_train * 0.85)

train_set = train_pre.iloc[:val_start_index].reset_index(drop=True)
val_set = train_pre.iloc[val_start_index:].reset_index(drop=True)
print(f"Temporal split -> train rows: {len(train_set)}, val rows: {len(val_set)}")

X_train = train_set[features]
y_train = train_set[TARGET]
X_val = val_set[features]
y_val = val_set[TARGET]
X_test = test_pre[features]
y_test = test_pre[TARGET]

# --- 2. TRAIN LIGHTGBM MODEL ---
# Parameters chosen to be robust for regression, similar logic to CatBoost setup
lgbm_params = {
    'n_estimators': 2000,
    'learning_rate': 0.06,
    'num_leaves': 31,         # Standard starting point
    'max_depth': -1,
    'random_state': SEED,
    'n_jobs': -1,
    'importance_type': 'gain' # Measures gain similar to CatBoost's FeatureImportance
}

print(f"\nTraining LightGBM with params: {lgbm_params}")
model = LGBMRegressor(**lgbm_params)

# Use callbacks for early stopping and logging
callbacks = [
    early_stopping(stopping_rounds=100),
    log_evaluation(period=100)
]

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="rmse",
    callbacks=callbacks
)

# --- 3. VALIDATION DIAGNOSTICS ---
val_pred = model.predict(X_val)
print("\nValidation metrics:")
print(f" Val RMSE: {rmse(y_val, val_pred):.4f}")
print(f" Val MAPE: {mape(y_val, val_pred):.4f}")

# Feature Importance
print("\nTop 20 feature importances (Gain):")
fi_df = pd.DataFrame({"feature": features, "importance": model.feature_importances_})
fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
print(fi_df.head(20).to_string(index=False))

# --- 4. CLEAN TEST EVALUATION (By Horizon) ---
y_test_pred = model.predict(X_test)
clean_rows = []
for hname, hlen in HORIZONS.items():
    n = min(hlen, len(test_pre))
    # Using test_pre because preprocessing changes row counts
    clean_rows.append({
        "Algorithm": "LightGBM",
        "Horizon": hname,
        "RMSE": round(rmse(y_test[:n], y_test_pred[:n]), 3),
        "MAPE": round(mape(y_test[:n], y_test_pred[:n]), 3)
    })

clean_table = pd.DataFrame(clean_rows)
print("\n=== Clean results ===")
print(clean_table.to_string(index=False))

# --- 5. PLOT 72H SAMPLE ---
n_show = min(168, len(test_pre))
plt.figure(figsize=(12, 3))
plt.plot(test_pre["datetime"].iloc[:n_show], test_pre[TARGET].iloc[:n_show], label="Actual", linewidth=1)
plt.plot(test_pre["datetime"].iloc[:n_show], y_test_pred[:n_show], label="LGBM Pred", linewidth=1, linestyle='--')
plt.xticks(rotation=20)
plt.legend()
plt.title("LightGBM - 72h sample (clean)")
plt.tight_layout()
plt.show()

# --- 6. ATTACKED DATA EVALUATION ---
att_files = glob.glob(os.path.join(ATTACKED_DIR, "**", "*.csv"), recursive=True)
print(f"\nFound {len(att_files)} attacked files for evaluation.")

attack_records = []
for fp in sorted(att_files):
    name = os.path.basename(fp)
    # Attempt to parse contamination, attack type, epsilon from filename
    contamination = None
    attack_type = None
    eps = None
    parts = name.replace(".csv", "").split()
    
    for p in parts:
        if p.endswith("%"):
            contamination = p
        elif p.upper() in ("FGSM", "BIM"):
            attack_type = p.upper()
        elif p.startswith("e="):
            try:
                eps = float(p.split("=")[1])
            except:
                pass
                
    if attack_type is None:
        # Fallback to parent folder name if available
        parent = os.path.basename(os.path.dirname(fp))
        if parent.upper() in ("FGSM", "BIM"):
            attack_type = parent.upper()
        else:
            attack_type = "UNKNOWN"

    # Load raw attacked file
    att_df_raw = load_csv(fp)
    
    # Merge with original test timeline
    test_att = safe_merge_test(test_raw, att_df_raw)
    
    # Re-create history window to compute lags correctly
    # Concatenate last part of train with the attacked test set
    history = pd.concat([train_raw.tail(168), test_att], axis=0).reset_index(drop=True)
    history_pre = preprocess_all(history)
    
    # Extract only the test portion
    attacked_pre = history_pre.iloc[-len(test_att):].reset_index(drop=True)
    
    X_att = attacked_pre[features]
    y_att = attacked_pre[TARGET].values
    
    # Predict
    y_att_pred = model.predict(X_att)
    
    # Compute metrics per horizon
    metrics = {}
    for hname, hlen in HORIZONS.items():
        n = min(hlen, len(attacked_pre))
        metrics[f"{hname}_RMSE"] = round(rmse(y_att[:n], y_att_pred[:n]), 3)
        metrics[f"{hname}_MAPE"] = round(mape(y_att[:n], y_att_pred[:n]), 3)
        
    attack_records.append({
        "file": os.path.relpath(fp),
        "attack": attack_type,
        "contamination": contamination,
        "eps": eps,
        **metrics
    })

df_attacked = pd.DataFrame(attack_records)

print("\n=== Attacked results (LightGBM) ===")
if df_attacked.empty:
    print("No attacked files found.")
else:
    # Sort for display
    df_attacked_sorted = df_attacked.sort_values(["attack", "contamination", "eps"], na_position="last")
    
    for (atk, cont), group in df_attacked_sorted.groupby(["attack", "contamination"]):
        print(f"\n{atk}   contamination {cont}")
        for _, row in group.sort_values("eps").iterrows():
            print(f" eps = {row['eps']}")
            print(f" 24h  RMSE {row['24h_RMSE']}  MAPE {row['24h_MAPE']}")
            print(f" 1m   RMSE {row['1m_RMSE']}  MAPE {row['1m_MAPE']}")
            print(f" 3m   RMSE {row['3m_RMSE']}  MAPE {row['3m_MAPE']}")
            print(f" 6m   RMSE {row['6m_RMSE']}  MAPE {row['6m_MAPE']}")

# Plot sample attacked if available
if not df_attacked.empty:
    sample_fp = df_attacked.iloc[0]["file"]
    print(f"\nShowing 72h sample for first attacked file: {sample_fp}")
    # We rely on the loop logic above, re-loading just for vis
    fp_abs = os.path.join(os.getcwd(), sample_fp) if not os.path.isabs(sample_fp) else sample_fp
    att_df_raw = load_csv(fp_abs)
    test_att = safe_merge_test(test_raw, att_df_raw)
    history = pd.concat([train_raw.tail(168), test_att], axis=0).reset_index(drop=True)
    history_pre = preprocess_all(history)
    attacked_pre = history_pre.iloc[-len(test_att):].reset_index(drop=True)
    y_pred_sample = model.predict(attacked_pre[features])
    
    n_show = min(168, len(attacked_pre))
    plt.figure(figsize=(12, 3))
    plt.plot(attacked_pre["datetime"].iloc[:n_show], attacked_pre[TARGET].iloc[:n_show], label="Actual")
    plt.plot(attacked_pre["datetime"].iloc[:n_show], y_pred_sample[:n_show], label="Pred")
    plt.xticks(rotation=20)
    plt.legend()
    plt.title("Attacked file: 72h sample")
    plt.tight_layout()
    plt.show()

# --- 7. SAVE MODEL ---
print(f"\nSaving model to: {MODEL_SAVE_PATH}")
if not os.path.exists(os.path.dirname(MODEL_SAVE_PATH)):
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH))

joblib.dump(model, MODEL_SAVE_PATH)

# Save metadata
with open(META_SAVE_PATH, "w") as f:
    f.write("LightGBM Clean Model Metadata\n")
    f.write("----------------------------------\n")
    f.write(f"Features used ({len(features)}):\n")
    for c in features:
        f.write(f"  - {c}\n")
    f.write("\nParameters:\n")
    for k, v in lgbm_params.items():
        f.write(f"  {k}: {v}\n")

print("Model saved successfully.")
print(f"Metadata saved to: {META_SAVE_PATH}")