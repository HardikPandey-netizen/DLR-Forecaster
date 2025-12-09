# app/state/model_state.py
from pydantic import BaseModel


class ActiveModel(BaseModel):
    """
    Simple global container for the currently selected model.
    The ID should match the keys used in your frontend predictions:
    - "CatBoost_EAT"
    - "CatBoost_Clean"
    - "XGBoost"
    - "LightGBM"
    """
    id: str = "CatBoost_EAT"


# Global instance imported by routers
active_model = ActiveModel()
