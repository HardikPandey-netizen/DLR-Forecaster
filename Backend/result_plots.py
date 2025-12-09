#%% -----------------------------------------------------------
# IMPORTS & GLOBAL SETTINGS
#--------------------------------------------------------------

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

from catboost import CatBoostRegressor
import xgboost as xgb
import joblib

plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.size"] = 11

# Use current working directory as project base (run from Backend/)
BASE_DIR = Path.cwd()

DATA_DIR = BASE_DIR / "Dataset"
CLEAN_DIR = DATA_DIR / "Clean data"
ATTACKED_DIR = DATA_DIR / "Attacked data"
FGSM_DIR = ATTACKED_DIR / "FGSM"
BIM_DIR = ATTACKED_DIR / "BIM"
MODELS_DIR = BASE_DIR / "Models"
EAT_MODELS_DIR = BASE_DIR / "EAT_Models"

TARGET = "Ampacity"

print("✔ Environment ready")
print("BASE_DIR:", BASE_DIR)


#%% -----------------------------------------------------------
# PREPROCESSING FUNCTIONS (COPIED FROM CatBoost_clean.ipynb)
#--------------------------------------------------------------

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
        df[f"{col}_lag1"]   = df[col].shift(1)
        df[f"{col}_lag24"]  = df[col].shift(24)
        df[f"{col}_lag168"] = df[col].shift(168)
        # rolling
        df[f"{col}_rmean3"]  = df[col].rolling(window=3, min_periods=1).mean()
        df[f"{col}_rmean24"] = df[col].rolling(window=24, min_periods=1).mean()
        df[f"{col}_rstd24"]  = df[col].rolling(window=24, min_periods=1).std().fillna(0.0)
    # interactions
    df["temp_x_wind"] = df["temp"] * df["Wind1"]
    df["ghi_x_hour"]  = df["GHI"] * df["hour_sin"]
    return df

def preprocess_all(df):
    df = df.sort_values("datetime").reset_index(drop=True)
    df = add_time_features(df)
    df = encode_winddir(df)
    df = add_lag_rolling_features(df, cols=["temp", "Wind1", "GHI"])
    # drop rows with NaNs caused by lagging at the top
    df = df.dropna().reset_index(drop=True)
    return df


#%% -----------------------------------------------------------
# LOAD CLEAN TEST DATA + FEATURE ENGINEERING (CatBoost/LGBM/EAT)
#--------------------------------------------------------------

test_raw = pd.read_csv(CLEAN_DIR / "Test_data.csv", parse_dates=["datetime"])

test_processed = preprocess_all(test_raw)
test_processed = test_processed.dropna().reset_index(drop=True)

y_test_cat = test_processed[TARGET].values
X_test_cat = test_processed.drop(columns=[TARGET])
X_test_cat_num = X_test_cat.drop(columns=["datetime"])

print("✔ Test data (preprocess_all) shape:", test_processed.shape)


#%% -----------------------------------------------------------
# LOAD MODELS (CatBoost, LightGBM, XGBoost, EAT ensemble)
#--------------------------------------------------------------

print("Loading models...")

# CatBoost clean
cb_clean = CatBoostRegressor()
cb_clean.load_model(str(MODELS_DIR / "catboost_clean.cbm"))
print("  ✔ CatBoost Clean loaded")

# LightGBM
lgbm_model = joblib.load(MODELS_DIR / "lgbm_clean.joblib")
print("  ✔ LightGBM loaded")

# XGBoost model
xgb_model = xgb.XGBRegressor()
xgb_model.load_model(str(MODELS_DIR / "xgb_model.json"))
print("  ✔ XGBoost loaded")

# EAT ensemble (multiple CatBoost models + weights)
import glob, json

eat_weights = json.load(open(EAT_MODELS_DIR / "eat_weights.json"))
eat_models = {}
for model_path in glob.glob(str(EAT_MODELS_DIR / "*.cbm")):
    name = Path(model_path).stem
    m = CatBoostRegressor()
    m.load_model(model_path)
    eat_models[name] = m

print(f"  ✔ EAT ensemble loaded ({len(eat_models)} models)")

def predict_eat(x):
    total = np.zeros(len(x))
    total_w = 0.0
    for name, model in eat_models.items():
        w = eat_weights.get(name, 1.0)
        total += w * model.predict(x)
        total_w += w
    if total_w == 0:
        return total
    return total / total_w


#%% -----------------------------------------------------------
# XGBOOST PIPELINE HELPERS (MATCH TRAINING SCRIPT)
#--------------------------------------------------------------

def infer_target(df):
    """Same logic as in your XGBoost training script."""
    for keyword in ['dlr','dynamic','rating','current','amp','capacity','thermal']:
        for col in df.columns:
            if keyword in col.lower():
                return col
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) == 0:
        return df.columns[-1]
    return numeric_cols[-1]

# Load Train/Test used for XGB training
xgb_train_csv = DATA_DIR / "Train_data.csv"
xgb_test_csv  = DATA_DIR / "Test_data.csv"

xgb_train_df = pd.read_csv(xgb_train_csv)
xgb_test_df  = pd.read_csv(xgb_test_csv)

xgb_target_col = infer_target(xgb_train_df)
xgb_features   = [c for c in xgb_train_df.columns if c != xgb_target_col]

print("XGBoost target column:", xgb_target_col)
print("XGBoost feature columns:", xgb_features)

# Load preprocessor that was saved in the training script
xgb_preprocessor = joblib.load(BASE_DIR / "preprocessor.pkl")
print("✔ Loaded preprocessor.pkl for XGBoost")

# Prepare XGB test input
if xgb_target_col in xgb_test_df.columns:
    y_test_xgb = xgb_test_df[xgb_target_col].values
else:
    y_test_xgb = np.full(len(xgb_test_df), np.nan)

X_test_raw_xgb = xgb_test_df[xgb_features].copy()
X_test_prep_xgb = xgb_preprocessor.transform(X_test_raw_xgb)
if hasattr(X_test_prep_xgb, "toarray"):
    X_test_prep_xgb = X_test_prep_xgb.toarray()

xgb_expected = xgb_model.get_booster().num_features()
print("XGBoost booster expects:", xgb_expected, "features")
print("X_test_prep_xgb shape:", X_test_prep_xgb.shape)

if X_test_prep_xgb.shape[1] != xgb_expected:
    raise ValueError(
        f"Shape mismatch for XGBoost: model expects {xgb_expected} features, "
        f"got {X_test_prep_xgb.shape[1]}"
    )


#%% -----------------------------------------------------------
# CLEAN SET PREDICTIONS + METRICS  (ALL MODELS)
#--------------------------------------------------------------

# CatBoost / EAT / LGBM on preprocess_all pipeline
y_pred_cb_clean = cb_clean.predict(X_test_cat_num.values)
y_pred_eat      = predict_eat(X_test_cat_num.values)
y_pred_lgbm     = lgbm_model.predict(X_test_cat_num)

# XGBoost on its own pipeline
y_pred_xgb = xgb_model.predict(X_test_prep_xgb)

def calc_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def calc_mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-6
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0

models = ["CatBoost_Clean", "CatBoost_EAT", "XGBoost", "LightGBM"]

rmse_clean = [
    calc_rmse(y_test_cat, y_pred_cb_clean),
    calc_rmse(y_test_cat, y_pred_eat),
    calc_rmse(y_test_xgb, y_pred_xgb),
    calc_rmse(y_test_cat, y_pred_lgbm),
]

mape_clean = [
    calc_mape(y_test_cat, y_pred_cb_clean),
    calc_mape(y_test_cat, y_pred_eat),
    calc_mape(y_test_xgb, y_pred_xgb),
    calc_mape(y_test_cat, y_pred_lgbm),
]

print("✔ Clean metrics:")
for m, r, mp in zip(models, rmse_clean, mape_clean):
    print(f"{m:15s}  RMSE = {r:8.2f}   MAPE = {mp:6.2f}%")


#%% -----------------------------------------------------------
# FIGURE 6.1 – Clean RMSE + MAPE
#--------------------------------------------------------------

def plot_fig6_1():
    x = np.arange(len(models))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.bar(x - width/2, rmse_clean, width, label="RMSE")
    ax1.set_ylabel("RMSE")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15)

    ax2 = ax1.twinx()
    ax2.bar(x + width/2, mape_clean, width, alpha=0.7, label="MAPE (%)")
    ax2.set_ylabel("MAPE (%)")

    ax1.set_title("Figure 6.1 – Model Performance on Clean Test Data")
    ax1.legend(loc="upper left")

    plt.tight_layout()
    plt.show()

plot_fig6_1()


#%% -----------------------------------------------------------
# FIGURE 6.2 – 24-step Actual vs Predicted (CatBoost EAT)
#   (you can change to 168 points + CatBoost_Clean to mimic original notebook)
#--------------------------------------------------------------

def plot_fig6_2():
    N = 24
    time_ = test_processed["datetime"].iloc[-N:]
    act   = y_test_cat[-N:]
    pred  = y_pred_eat[-N:]

    plt.figure(figsize=(7, 4))
    plt.plot(time_, act, marker='o', label="Actual Ampacity")
    plt.plot(time_, pred, marker='o', linestyle='--', label="Predicted (CatBoost EAT)")

    plt.title("Figure 6.2 – 24-Hour Multi-Horizon Forecast")
    plt.xlabel("Time")
    plt.ylabel("Ampacity (A)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_fig6_2()


#%% -----------------------------------------------------------
# HELPER – Evaluate attacked datasets (FGSM/BIM) FOR ALL MODELS
#--------------------------------------------------------------

def evaluate_attacked(csv_path):
    """
    Evaluates:
      - CatBoost_Clean, CatBoost_EAT, LightGBM using preprocess_all.
      - XGBoost using original Test_data + preprocessor pipeline.
    Returns RMSE list in same order as 'models'.
    """
    att_df_raw = pd.read_csv(csv_path)

    # Parse datetime if present
    if "datetime" in att_df_raw.columns:
        att_df_raw["datetime"] = pd.to_datetime(att_df_raw["datetime"])

    # ---------- A) CatBoost / EAT / LightGBM ----------
    df_cat = preprocess_all(att_df_raw).dropna().reset_index(drop=True)
    y_true_cat = df_cat[TARGET].values
    X_cat = df_cat.drop(columns=[TARGET, "datetime"])

    y_cb    = cb_clean.predict(X_cat.values)
    y_eat_  = predict_eat(X_cat.values)
    y_lgbm_ = lgbm_model.predict(X_cat)

    # ---------- B) XGBoost (merge temp into Test_data, then preprocess) ----------
    base_test = xgb_test_df.copy()

    if "temp" not in att_df_raw.columns:
        raise ValueError("Attacked file has no 'temp' column (required for XGB merge).")

    if "datetime" in att_df_raw.columns and "datetime" in base_test.columns:
        base_test["datetime"] = pd.to_datetime(base_test["datetime"])
        merged = base_test.merge(
            att_df_raw[["datetime", "temp"]],
            on="datetime",
            how="left",
            suffixes=("", "_att"),
        )
        merged["temp"] = merged["temp_att"].fillna(merged["temp"])
        merged = merged.drop(columns=["temp_att"])
    else:
        merged = base_test.copy()
        n = min(len(merged), len(att_df_raw))
        merged.loc[:n-1, "temp"] = att_df_raw["temp"].values[:n]

    X_att_xgb_raw = merged[xgb_features].copy()
    y_true_xgb_att = merged[xgb_target_col].values

    X_att_prep = xgb_preprocessor.transform(X_att_xgb_raw)
    if hasattr(X_att_prep, "toarray"):
        X_att_prep = X_att_prep.toarray()

    if X_att_prep.shape[1] != xgb_expected:
        raise ValueError(
            f"XGB attacked features mismatch: expected {xgb_expected}, got {X_att_prep.shape[1]}"
        )

    y_xgb_ = xgb_model.predict(X_att_prep)

    # ---------- C) RMSE list ----------
    return [
        calc_rmse(y_true_cat, y_cb),
        calc_rmse(y_true_cat, y_eat_),
        calc_rmse(y_true_xgb_att, y_xgb_),
        calc_rmse(y_true_cat, y_lgbm_),
    ]


#%% -----------------------------------------------------------
# FIGURE 6.3 – FGSM Attack Impact (e.g. 50% FGSM e=1)
#--------------------------------------------------------------

fgsm_file = FGSM_DIR / "50% FGSM e=1.csv"
rmse_fgsm = evaluate_attacked(fgsm_file)

def plot_fig6_3():
    x = np.arange(len(models))
    plt.figure(figsize=(7, 4))
    plt.bar(x - 0.2, rmse_clean, width=0.4, label="Clean")
    plt.bar(x + 0.2, rmse_fgsm, width=0.4, label="FGSM")

    plt.xticks(x, models, rotation=15)
    plt.ylabel("RMSE")
    plt.title("Figure 6.3 – RMSE Before & After FGSM Attack")
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_fig6_3()


#%% -----------------------------------------------------------
# FIGURE 6.4 – BIM Attack Impact (e.g. 50% BIM e=1)
#--------------------------------------------------------------

bim_file = BIM_DIR / "50% BIM e=1.csv"
rmse_bim = evaluate_attacked(bim_file)

def plot_fig6_4():
    x = np.arange(len(models))
    plt.figure(figsize=(7, 4))
    plt.bar(x, rmse_bim, color="orange")

    plt.xticks(x, models, rotation=15)
    plt.ylabel("RMSE")
    plt.title("Figure 6.4 – RMSE Under BIM Attack")
    plt.tight_layout()
    plt.show()

plot_fig6_4()


#%% -----------------------------------------------------------
# FIGURE 6.5 – Real-Time Window (simulated using clean test set)
#--------------------------------------------------------------

def plot_fig6_5():
    N = 30
    dfw = pd.DataFrame({
        "time": test_processed["datetime"].iloc[:N],
        "actual": y_test_cat[:N],
        "predicted": y_pred_eat[:N]
    })

    plt.figure(figsize=(7, 4))
    plt.plot(dfw["time"], dfw["actual"], marker='o', label="Actual Ampacity")
    plt.plot(dfw["time"], dfw["predicted"], marker='o', linestyle='--',
             label="Predicted (CatBoost EAT)")

    plt.title("Figure 6.5 – Real-Time Ampacity Monitoring Window")
    plt.xlabel("Time")
    plt.ylabel("Ampacity (A)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_fig6_5()


#%% -----------------------------------------------------------
# FIGURE 6.6 – Clean vs Attacked Temp + Ampacity Drift (FGSM)
#--------------------------------------------------------------

# Use same FGSM file as in Fig 6.3
att_df_fgsm = pd.read_csv(fgsm_file)
if "datetime" in att_df_fgsm.columns:
    att_df_fgsm["datetime"] = pd.to_datetime(att_df_fgsm["datetime"])

att_p = preprocess_all(att_df_fgsm).dropna().reset_index(drop=True)

N = 30
clean_slice = test_processed.iloc[:N]
att_slice   = att_p.iloc[:N]

temp_clean = clean_slice["temp"].values
temp_att   = att_slice["temp"].values

# Use CatBoost clean to illustrate drift
X_clean_cb = clean_slice.drop(columns=["datetime", TARGET])
X_att_cb   = att_slice.drop(columns=["datetime", TARGET])

clean_pred_cb = cb_clean.predict(X_clean_cb.values)
att_pred_cb   = cb_clean.predict(X_att_cb.values)

ampacity_drift = att_pred_cb - clean_pred_cb
time_labels = clean_slice["datetime"].dt.strftime("%H:%M")

def plot_fig6_6():
    fig, ax1 = plt.subplots(figsize=(7, 4))

    ax1.plot(time_labels, temp_clean, marker='o', label="Clean Temp")
    ax1.plot(time_labels, temp_att, marker='o', linestyle='--', label="Attacked Temp")
    ax1.set_ylabel("Temperature (°C)")

    ax2 = ax1.twinx()
    ax2.plot(time_labels, ampacity_drift, marker='s', color="red", label="Ampacity Drift")
    ax2.set_ylabel("Drift (A)")

    fig.suptitle("Figure 6.6 – Temperature Attack → Ampacity Drift (CatBoost Clean)")
    ax1.legend(loc="upper left")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

plot_fig6_6()


#%% -----------------------------------------------------------
print("✔ All figures (6.1 – 6.6) generated successfully.")
