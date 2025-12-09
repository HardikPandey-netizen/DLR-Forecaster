# app/routers/model_selection.py
from fastapi import APIRouter
from pydantic import BaseModel

from app.state.model_state import active_model

router = APIRouter()


class SelectModelRequest(BaseModel):
    model_id: str


@router.post("/api/active-model")
async def set_active_model(payload: SelectModelRequest):
    """
    Called by the main frontend whenever the user selects a different model.
    Example body:
    { "model_id": "CatBoost_EAT" }
    """
    active_model.id = payload.model_id
    print(f"🎯 Active model set to: {active_model.id}")
    return {"status": "ok", "active_model": active_model.id}


@router.get("/api/active-model")
async def get_active_model():
    """
    Optional helper endpoint — lets any client ask:
    "Which model is currently selected?"
    """
    return {"active_model": active_model.id}
