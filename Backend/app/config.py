import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Paths
DATA_DIR = os.path.join(BASE_DIR, "Dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EAT_MODELS_DIR = os.path.join(BASE_DIR, "EAT_Models")

DATA_FILE = os.path.join(DATA_DIR, "One_and_half_year_data.csv")

# --- MODELS ---
CATBOOST_CLEAN_PATH = os.path.join(MODELS_DIR, "catboost_clean.cbm")
# NEW: LightGBM Path
LGBM_CLEAN_PATH = os.path.join(MODELS_DIR, "lgbm_clean.joblib")

XGBOOST_PATH = os.path.join(MODELS_DIR, "xgb_model.json") 

# Preprocessors
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")
PCA_PATH = os.path.join(MODELS_DIR, "pca.pkl")

TARGET = "Ampacity"
INPUT_HISTORY = 168
STREAM_SPEED = 0.2