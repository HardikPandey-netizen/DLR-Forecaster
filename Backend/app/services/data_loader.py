import os
import pandas as pd
from app.config import DATA_FILE
from app.services.feature_eng import preprocess_full_dataset

class DataManager:
    def __init__(self):
        self.data = None

    def load_data(self):
        if os.path.exists(DATA_FILE):
            print(f"📂 Loading dataset: {DATA_FILE}")
            raw_df = pd.read_csv(DATA_FILE)
            self.data = preprocess_full_dataset(raw_df)
            print(f"✅ Data Processed: {len(self.data)} rows")
        else:
            print(f"❌ Critical: Dataset not found at {DATA_FILE}")

data_manager = DataManager()