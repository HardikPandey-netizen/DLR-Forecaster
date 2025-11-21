# backend/app/services/model_manager.py
import os
import json
import glob
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from app.config import (
    CATBOOST_CLEAN_PATH, XGBOOST_PATH, LGBM_CLEAN_PATH, EAT_MODELS_DIR, 
    PREPROCESSOR_PATH, PCA_PATH
)

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

class ModelManager:
    def __init__(self):
        self.models = {}
        self.pipelines = {} # Stores preprocessor and PCA
        self.eat_ensemble = {"models": {}, "weights": {}}

    def load_models(self):
        print("⚙️ Loading Artifacts...")

        # 1. Load Preprocessing Pipelines
        if os.path.exists(PREPROCESSOR_PATH):
            self.pipelines["preprocessor"] = joblib.load(PREPROCESSOR_PATH)
            print("   ✅ Preprocessor Loaded")
        
        if os.path.exists(PCA_PATH):
            self.pipelines["pca"] = joblib.load(PCA_PATH)
            print("   ✅ PCA Loaded")

        # 2. Load XGBoost
        if os.path.exists(XGBOOST_PATH):
            try:
                xg = xgb.XGBRegressor()
                xg.load_model(XGBOOST_PATH)
                self.models["xgboost"] = xg
                print("   ✅ XGBoost Loaded")
            except Exception as e:
                print(f"   ❌ Failed XGBoost: {e}")

        # 3. Load CatBoost (Clean)
        if os.path.exists(CATBOOST_CLEAN_PATH) and CatBoostRegressor:
            cb = CatBoostRegressor()
            cb.load_model(CATBOOST_CLEAN_PATH)
            self.models["catboost_clean"] = cb
            print("   ✅ CatBoost Loaded")

        # 4. NEW: Load LightGBM
        if os.path.exists(LGBM_CLEAN_PATH):
            try:
                # LightGBM trained via sklearn API and saved via joblib
                lgbm = joblib.load(LGBM_CLEAN_PATH)
                self.models["lightgbm"] = lgbm
                print("   ✅ LightGBM Loaded")
            except Exception as e:
                print(f"   ❌ Failed LightGBM: {e}")

        # 5. Load EAT Ensemble
        if os.path.exists(EAT_MODELS_DIR) and CatBoostRegressor:
            self._load_eat()

    def _load_eat(self):
        weights_path = os.path.join(EAT_MODELS_DIR, "eat_weights.json")
        if os.path.exists(weights_path):
            with open(weights_path, "r") as f:
                self.eat_ensemble["weights"] = json.load(f)

        cbm_files = glob.glob(os.path.join(EAT_MODELS_DIR, "*.cbm"))
        for path in cbm_files:
            name = os.path.splitext(os.path.basename(path))[0]
            cb = CatBoostRegressor()
            cb.load_model(path)
            self.eat_ensemble["models"][name] = cb
        
        if self.eat_ensemble["models"]:
            self.models["catboost_eat"] = True

    def predict(self, model_key, df_input):
        """
        df_input: A pandas DataFrame (1 row) containing raw features.
        """
        # --- XGBoost Specific Pipeline ---
        if model_key == "xgboost":
            return self._predict_xgboost(df_input)
        
        # --- NEW: LightGBM Pipeline ---
        if model_key == "lightgbm":
            if "lightgbm" in self.models:
                try:
                    # LGBM via sklearn API handles DataFrames natively
                    return float(self.models["lightgbm"].predict(df_input)[0])
                except Exception as e:
                    print(f"LGBM Error: {e}")
                    return 0.0
            return 0.0

        # --- CatBoost (Can handle raw features usually, or use numpy) ---
        X_raw = df_input.values 
        
        if model_key == "catboost_eat":
            return self._predict_eat(X_raw)

        if model_key in self.models:
            try:
                pred = self.models[model_key].predict(X_raw)
                return float(pred[0])
            except:
                return 0.0
        return 0.0

    def _predict_xgboost(self, df_input):
        if "xgboost" not in self.models:
            return 0.0
        
        try:
            if "preprocessor" in self.pipelines:
                X_trans = self.pipelines["preprocessor"].transform(df_input)
            else:
                X_trans = df_input.values 

            if "pca" in self.pipelines:
                X_trans = self.pipelines["pca"].transform(X_trans)

            pred = self.models["xgboost"].predict(X_trans)
            return float(pred[0])
        except Exception as e:
            print(f"XGB Error: {e}")
            return 0.0

    def _predict_eat(self, X_input):
        if not self.eat_ensemble["models"]: return 0.0
        final, total_w = 0.0, 0.0
        for name, model in self.eat_ensemble["models"].items():
            pred = float(model.predict(X_input)[0])
            w = self.eat_ensemble["weights"].get(name, 1.0)
            final += pred * w
            total_w += w
        return final / total_w if total_w > 0 else 0.0

model_manager = ModelManager()