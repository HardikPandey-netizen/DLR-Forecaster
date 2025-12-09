import asyncio
import random
from datetime import datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

# Import model manager to allow real predictions if needed later
from app.services.model_manager import model_manager  # currently unused, kept for future use
from app.state.model_state import active_model

router = APIRouter()


# --- 1. GLOBAL ATTACK STATE -------------------------------------------------
class AttackConfig(BaseModel):
    mode: str = "None"       # "None", "FGSM", "BIM"
    epsilon: float = 0.0
    contamination: int = 0   # 0–100 % of points attacked


current_attack = AttackConfig()


@router.post("/api/set-attack")
async def set_attack(config: AttackConfig):
    """
    Existing endpoint to configure FGSM/BIM-style attacks.
    """
    global current_attack
    current_attack = config
    print(f"⚠️ Attack Updated: {config}")
    return {"status": "ok", "config": config}


def apply_adversarial_attack(temp_value: float, config: AttackConfig) -> float:
    """
    Apply simple adversarial noise to the temperature value based
    on FGSM/BIM style settings.
    """
    if config.mode == "None" or config.contamination == 0:
        return temp_value

    # Contamination probability
    if random.randint(1, 100) > config.contamination:
        return temp_value

    TEMP_STD = 2.5

    if config.mode == "FGSM":
        noise = config.epsilon * TEMP_STD
        return temp_value + noise

    elif config.mode == "BIM":
        alpha = config.epsilon * 0.25
        steps = max(1, min(10, int(config.epsilon)))
        noise = 0
        for _ in range(steps):
            noise += alpha * TEMP_STD
        return temp_value + noise

    return temp_value


# --- 2. HELPER: Simulated multi-model predictions ---------------------------
def _simulate_predictions(actual_ampacity: float, attacked_temp: float) -> dict:
    """
    Simulates the predictions for each model based on the attacked temperature.
    Keys match the IDs used in the frontend dashboard.
    """
    # If temp goes up (attacked), capacity goes down
    noise_factor = (attacked_temp - 27.0) * 10

    return {
        "CatBoost_EAT": actual_ampacity + random.uniform(0, 10),
        "CatBoost_Clean": actual_ampacity - noise_factor,
        "XGBoost": (actual_ampacity - noise_factor) - 5,
        # Simulated LightGBM behaves similar to CatBoost_Clean
        "LightGBM": (actual_ampacity - noise_factor) - 2,
    }


# --- 3. MAIN DASHBOARD WEBSOCKET (ALL MODELS) -------------------------------
@router.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    """
    Existing WebSocket used by your current React dashboard.

    Now additionally includes:
      - "selected_model": current global model ID (string)
      - "selected_prediction": numeric value for that model
    """
    print("⏳ Waiting for client connection on /ws/stream...")
    await websocket.accept()
    print("✅ Client Connected on /ws/stream")

    try:
        while True:
            current_time = datetime.now().strftime("%H:%M:%S")

            # 1. Base features (simulated)
            raw_temp = round(27.0 + random.uniform(-1, 1), 1)

            # 2. Apply adversarial attack
            attacked_temp = apply_adversarial_attack(raw_temp, current_attack)

            # 3. "True" ampacity (simulated)
            actual = 1150.0 + random.uniform(-20, 20)

            # 4. Multi-model predictions (simulated)
            predictions = _simulate_predictions(actual, attacked_temp)

            # 5. Selected model (global) + its prediction
            model_id = active_model.id
            selected_prediction = predictions.get(model_id)

            data = {
                "timestamp": current_time,
                "actual_ampacity": actual,
                "input_features": {
                    "temp": round(attacked_temp, 2),
                    "wind": round(22.3 + random.uniform(-2, 2), 1),
                    "ghi": round(433.0 + random.uniform(-10, 10), 0),
                    "wind_dir": 20.0,
                },
                "predictions": predictions,
                # NEW: extra info so the main UI knows which model is “active”
                "selected_model": model_id,
                "selected_prediction": selected_prediction,
                "debug_info": {
                    "clean_temp": raw_temp,
                    "attacked_temp": round(attacked_temp, 2),
                },
            }

            await websocket.send_json(data)
            await asyncio.sleep(2.0)

    except WebSocketDisconnect:
        print("📴 Client disconnected from /ws/stream")
    except Exception as e:
        print(f"❌ Error in /ws/stream: {e}")
        await websocket.close()


# --- 4. SECOND WEBSOCKET: ONLY SELECTED MODEL -------------------------------
@router.websocket("/ws/stream-selected")
async def websocket_selected_endpoint(websocket: WebSocket):
    """
    New WebSocket endpoint for your SECOND frontend.

    It streams ONLY:
      - the currently selected model name
      - its prediction
      - the underlying features / actual value

    URL to use in another frontend:
        ws://localhost:8000/ws/stream-selected
    """
    print("⏳ Waiting for client connection on /ws/stream-selected...")
    await websocket.accept()
    print("✅ Client Connected on /ws/stream-selected")

    try:
        while True:
            current_time = datetime.now().strftime("%H:%M:%S")

            # Same base simulation as the main stream
            raw_temp = round(27.0 + random.uniform(-1, 1), 1)
            attacked_temp = apply_adversarial_attack(raw_temp, current_attack)
            actual = 1150.0 + random.uniform(-20, 20)

            predictions = _simulate_predictions(actual, attacked_temp)

            # Use the global active model
            model_id = active_model.id
            selected_prediction = predictions.get(model_id)

            data = {
                "timestamp": current_time,
                "model": model_id,
                "actual_ampacity": actual,
                "input_features": {
                    "temp": round(attacked_temp, 2),
                    "wind": round(22.3 + random.uniform(-2, 2), 1),
                    "ghi": round(433.0 + random.uniform(-10, 10), 0),
                    "wind_dir": 20.0,
                },
                "prediction": selected_prediction,
                "debug_info": {
                    "clean_temp": raw_temp,
                    "attacked_temp": round(attacked_temp, 2),
                },
            }

            await websocket.send_json(data)
            await asyncio.sleep(2.0)

    except WebSocketDisconnect:
        print("📴 Client disconnected from /ws/stream-selected")
    except Exception as e:
        print(f"❌ Error in /ws/stream-selected: {e}")
        await websocket.close()
