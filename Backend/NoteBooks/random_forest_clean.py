# %%
"""prj4_rf_consolidated.ipynb

Random Forest notebook-style script
IMPROVED:
1. Adds Lag & Rolling features (Critical for beating the paper).
2. Uses Paper Hyperparameters.
3. Saves 'rf_preprocessor.pkl' for backend compatibility.
"""

# %%
import os
import glob
import math
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings("ignore")

# %%
TRAIN_CSV = "../Dataset/Train_data.csv"
TEST_CSV  = "../Dataset/Test_data.csv"
ATTACKED_DIR = "../Dataset/Attacked data"
MODEL_DIR = "../Models"
HORIZONS = {"24h": 24, "1m": 720, "3m": 2160, "6m": 4320}
SEED = 42

# %%
train = pd.read_csv(TRAIN_CSV)
test  = pd.read_csv(TEST_CSV)

# %%
# === FEATURE ENGINEERING ===
def add_time_features(df):
    df = df.copy()
    dt_col = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
    if not dt_col: return df
    col = dt_col[0]
    
    temp_dt = pd.to_datetime(df[col], errors='coerce')
    
    # Cyclical encoding
    df['Hour_Sin'] = np.sin(2 * np.pi * temp_dt.dt.hour / 24)
    df['Hour_Cos'] = np.cos(2 * np.pi * temp_dt.dt.hour / 24)
    df['Month_Sin'] = np.sin(2 * np.pi * temp_dt.dt.month / 12)
    df['Month_Cos'] = np.cos(2 * np.pi * temp_dt.dt.month / 12)
    
    df[['Hour_Sin', 'Hour_Cos', 'Month_Sin', 'Month_Cos']] = df[['Hour_Sin', 'Hour_Cos', 'Month_Sin', 'Month_Cos']].fillna(0)
    return df

def add_lag_features(df):
    # These features help the model see "trends" and "recent history"
    df = df.copy()
    target_cols = ['temp', 'Wind1', 'GHI']
    
    # Ensure columns exist before processing
    valid_cols = [c for c in target_cols if c in df.columns]
    
    for col in valid_cols:
        # What happened 1 hour ago?
        df[f'{col}_lag1'] = df[col].shift(1)
        # What happened yesterday same time?
        df[f'{col}_lag24'] = df[col].shift(24)
        # Average of last 3 hours (smooths out noise)
        df[f'{col}_roll_mean3'] = df[col].rolling(window=3, min_periods=1).mean()
        # Average of last 24 hours (daily trend)
        df[f'{col}_roll_mean24'] = df[col].rolling(window=24, min_periods=1).mean()
    
    return df

# 1. Prepare Training Data
print("Generating features for Training data...")
train_proc = add_time_features(train)
train_proc = add_lag_features(train_proc)
# Drop the first 24 rows of training because they have NaNs from lagging
train_proc = train_proc.dropna().reset_index(drop=True)

# 2. Prepare Test Data (With Correct Lags)
# We must append the last 24 hours of Train to Test BEFORE creating lags, 
# otherwise the first day of Test data will have empty features.
print("Generating features for Test data...")
lookback_window = 24
last_train_window = train.tail(lookback_window)
test_with_history = pd.concat([last_train_window, test], axis=0, ignore_index=True)

test_proc_full = add_time_features(test_with_history)
test_proc_full = add_lag_features(test_proc_full)

# Slice back to original test size
test_proc = test_proc_full.iloc[lookback_window:].reset_index(drop=True)

# %%
def infer_target(df):
    for keyword in ['dlr','dynamic','rating','current','amp','capacity','thermal']:
        for col in df.columns:
            if keyword in col.lower():
                return col
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) == 0:
        return df.columns[-1]
    return numeric_cols[-1]

target_col = infer_target(train)
# Exclude non-feature columns
drop_cols = [target_col, 'datetime', 'Timestamp', 'date']
features = [c for c in train_proc.columns if c not in drop_cols]

print(f"Training with {len(features)} features: {features}")

# %%
X = train_proc[features].copy()
y = train_proc[target_col].copy()
X_test_raw = test_proc[features].copy()

# Identify numeric / categorical
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

# %%
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, categorical_cols)
], remainder='drop')

# %%
# Train/Validation Split
X_train_full, X_val_full, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=SEED)

preprocessor.fit(X_train_full)
X_train = preprocessor.transform(X_train_full)
X_val   = preprocessor.transform(X_val_full)
X_test_prep = preprocessor.transform(X_test_raw)

if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()
    X_val = X_val.toarray()
    X_test_prep = X_test_prep.toarray()

# %%
# PCA (Optional, usually not needed for RF but kept for consistency)
n_features = X_train.shape[1]
n_components = min(30, n_features)
if n_components < n_features:
    pca = PCA(n_components=n_components, random_state=SEED)
    X_train = pca.fit_transform(X_train)
    X_val = pca.transform(X_val)
    X_test_prep = pca.transform(X_test_prep)

# %%
# === RANDOM FOREST MODEL ===
# Paper Parameters
rf_model = RandomForestRegressor(
    n_estimators=100,        
    max_depth=None,          
    min_samples_split=2,     
    min_samples_leaf=1,      
    max_features=1.0,        
    n_jobs=6,
    random_state=42          
)

print("Training Random Forest...")
rf_model.fit(X_train, y_train)

# %%
def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

def mape(y_true, y_pred):
    y = np.array(y_true, dtype=float)
    y = np.where(np.abs(y) < 1e-6, 1e-6, y)
    return np.mean(np.abs((y - y_pred) / y)) * 100.0

# %%
y_val_pred_rf = rf_model.predict(X_val)
print("=== Validation diagnostics ===")
print("RF val RMSE:", round(rmse(y_val, y_val_pred_rf), 4))
print("RF val R2  :", round(r2_score(y_val, y_val_pred_rf), 4))

# %%
y_test_pred_rf = rf_model.predict(X_test_prep)
y_test_true = None
if target_col in test.columns:
    y_test_true = test[target_col].values
else:
    y_test_true = np.full(y_test_pred_rf.shape, np.nan)

def horizon_table(y_true, y_pred, algo_name):
    rows = []
    for hname, hlen in HORIZONS.items():
        n = min(hlen, len(y_true))
        if np.isnan(y_true).all():
            rm = np.nan
            mp = np.nan
        else:
            rm = round(rmse(y_true[:n], y_pred[:n]), 3)
            mp = round(mape(y_true[:n], y_pred[:n]), 3)
        rows.append({"Algorithm": algo_name, "Horizon": hname, "RMSE": rm, "MAPE": mp})
    return pd.DataFrame(rows)

clean_rf = horizon_table(y_test_true, y_test_pred_rf, "RandomForest")
print("\n=== Clean results ===")
print(clean_rf.to_string(index=False))

# %%
os.makedirs("results", exist_ok=True)
clean_rf.to_csv("results/clean_results_rf.csv", index=False)
try:
    joblib.dump(rf_model, os.path.join(MODEL_DIR, "rf_model.pkl"))
except Exception:
    pass

# %%
# Visualizations
if not np.isnan(y_test_true).all():
    slice_n = min(720, len(y_test_true))
    plt.figure(figsize=(14,4))
    plt.plot(range(slice_n), y_test_true[:slice_n], label="Actual", linewidth=1)
    plt.plot(range(slice_n), y_test_pred_rf[:slice_n], label="RF Pred", linestyle=":", linewidth=1, color='orange')
    plt.title("Actual vs Predicted (first 720 samples)")
    plt.xlabel("Index")
    plt.ylabel(target_col)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/time_series_slice_rf.png", dpi=150)
    plt.show()

# Feature Importance
try:
    if hasattr(preprocessor, "get_feature_names_out"):
        fnames = preprocessor.get_feature_names_out()
    else:
        fnames = ["f"+str(i) for i in range(X_train.shape[1])]
    
    if hasattr(rf_model, "feature_importances_"):
        fi_rf = pd.Series(rf_model.feature_importances_, index=fnames).sort_values(ascending=False)
        top_n = min(20, len(fi_rf))
        plt.figure(figsize=(10, max(3, top_n * 0.35)))
        plt.barh(fi_rf.index[:top_n][::-1], fi_rf.values[:top_n][::-1], color='green')
        plt.title("Random Forest Feature Importance")
        plt.tight_layout()
        plt.savefig("results/feature_importance_rf.png", dpi=150)
        plt.show()
except Exception:
    pass

# %%
# Attacked Data Processing
def safe_merge_test(base_df, att_df):
    if (target_col in att_df.columns) and (len(att_df) == len(base_df)):
        return att_df.copy()
    out = base_df.copy()
    if "datetime" in out.columns: out['datetime'] = out['datetime'].astype(str)
    if "datetime" in att_df.columns: att_df['datetime'] = att_df['datetime'].astype(str)
    if "temp" not in att_df.columns: return out
    
    if "datetime" in att_df.columns and "datetime" in out.columns:
        merged = pd.merge(out.drop(columns=["temp"]), att_df[["datetime", "temp"]], on="datetime", how="left")
        merged["temp"] = merged["temp"].fillna(out["temp"].values)
        out = merged
    else:
        out = base_df.copy()
        out.loc[: len(att_df)-1, "temp"] = att_df["temp"].values[: len(out)]
    return out

att_files = glob.glob(os.path.join(ATTACKED_DIR, "**", "*.csv"), recursive=True)
attack_records = []
for fp in sorted(att_files):
    name = os.path.basename(fp)
    contamination = None; attack_type = None; eps = None
    parts = name.replace(".csv", "").split()
    for p in parts:
        if p.endswith("%"): contamination = p
        elif p.upper() in ("FGSM","BIM"): attack_type = p.upper()
        elif p.startswith("e="):
            try: eps = float(p.split("=")[1])
            except: pass
    if attack_type is None:
        attack_type = os.path.basename(os.path.dirname(fp)).upper() if os.path.dirname(fp) else "UNKNOWN"

    att_df_raw = pd.read_csv(fp)
    
    # Apply Time Features
    att_df_proc = add_time_features(att_df_raw)
    
    # Merge FIRST, then Apply Lags? 
    # Actually, attacked files are usually just "test data with corrupted columns".
    # So we should treat them exactly like 'test' above: prepend history, then lag.
    
    # Re-create the history context for this attacked file
    att_with_history = pd.concat([last_train_window, att_df_proc], axis=0, ignore_index=True)
    # Note: If att_df_proc is missing cols (like GHI), this might create NaNs.
    # We assume attacked files have same structure as Test.
    
    att_with_lags = add_lag_features(att_with_history)
    att_final = att_with_lags.iloc[lookback_window:].reset_index(drop=True)

    # Now we have features. But wait, safe_merge_test was designed to merge 'temp' back into 'test'.
    # If we regenerate features from scratch on the attacked file, we might be safer.
    
    # Let's trust the feature generation on the attacked file directly 
    # (assuming it has all columns needed for features).
    X_att_raw = att_final[features].copy()
    
    # Ensure no NaN features (imputer will handle, but good to check)
    X_att_trans = preprocessor.transform(X_att_raw)
    
    if hasattr(X_att_trans, "toarray"): X_att_trans = X_att_trans.toarray()
    if n_components < n_features: X_att_trans = pca.transform(X_att_trans)
        
    y_att_true = att_final[target_col].values if target_col in att_final.columns else np.full(X_att_trans.shape[0], np.nan)
    y_att_pred_rf = rf_model.predict(X_att_trans)
    
    rec = {"file": os.path.relpath(fp), "attack": attack_type, "contamination": contamination, "eps": eps}
    for hname, hlen in HORIZONS.items():
        n = min(hlen, len(y_att_true))
        if np.isnan(y_att_true).all():
            rec[f"RF_{hname}_RMSE"] = np.nan
            rec[f"RF_{hname}_MAPE"] = np.nan
        else:
            rec[f"RF_{hname}_RMSE"] = round(rmse(y_att_true[:n], y_att_pred_rf[:n]), 3)
            rec[f"RF_{hname}_MAPE"] = round(mape(y_att_true[:n], y_att_pred_rf[:n]), 3)
    attack_records.append(rec)

df_attacked = pd.DataFrame(attack_records)
if not df_attacked.empty:
    print("\n=== Attacked results (per file) ===")
    print(df_attacked.to_string(index=False))
    df_attacked.to_csv("results/attacked_results_rf.csv", index=False)
    
    group_cols = ["attack", "contamination"]
    agg_map = {}
    for h in HORIZONS.keys():
        agg_map[f"RF_{h}_RMSE"] = "mean"
        agg_map[f"RF_{h}_MAPE"] = "mean"
    
    valid_cols = [c for c in group_cols if c in df_attacked.columns]
    if valid_cols:
        grouped = df_attacked.groupby(valid_cols).agg(agg_map).reset_index()
        print("\n=== Attacked results grouped (averaged) ===")
        print(grouped.to_string(index=False))

# %%
print("\nSaved models:")
print(" Random Forest ->", os.path.join(MODEL_DIR, "rf_model.pkl"))

# Save preprocessor with unique name
joblib.dump(preprocessor, "rf_preprocessor.pkl")
print("✅ rf_preprocessor.pkl saved.")