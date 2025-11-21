import numpy as np
import pandas as pd

def add_time_features(df):
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["dayofyear"] = df["datetime"].dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    return df

def encode_winddir(df):
    df = df.copy()
    df["WinDir"] = pd.to_numeric(df["WinDir"], errors="coerce").fillna(0.0)
    rad = np.deg2rad(df["WinDir"].values)
    df["winddir_sin"] = np.sin(rad)
    df["winddir_cos"] = np.cos(rad)
    return df

def add_lag_rolling_features(df):
    cols = ["temp", "Wind1", "GHI"]
    df = df.copy()
    for col in cols:
        df[f"{col}_lag1"] = df[col].shift(1)
        df[f"{col}_lag24"] = df[col].shift(24)
        df[f"{col}_lag168"] = df[col].shift(168)
        df[f"{col}_rmean3"] = df[col].rolling(window=3, min_periods=1).mean()
        df[f"{col}_rmean24"] = df[col].rolling(window=24, min_periods=1).mean()
        df[f"{col}_rstd24"] = df[col].rolling(window=24, min_periods=1).std().fillna(0.0)
    
    df["temp_x_wind"] = df["temp"] * df["Wind1"]
    df["ghi_x_hour"] = df["GHI"] * df["hour_sin"]
    return df

def preprocess_full_dataset(df):
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    df = add_time_features(df)
    df = encode_winddir(df)
    df = add_lag_rolling_features(df)
    return df.fillna(0)