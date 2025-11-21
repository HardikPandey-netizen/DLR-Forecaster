import asyncio
import json
import random
from datetime import datetime
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

# Import model manager to allow real predictions if needed later
from app.services.model_manager import model_manager

router = APIRouter()

# --- 1. GLOBAL ATTACK STATE ---
class AttackConfig(BaseModel):
    mode: str = "None"
    epsilon: float = 0.0
    contamination: int = 0 

current_attack = AttackConfig()

@router.post("/api/set-attack")
async def set_attack(config: AttackConfig):
    global current_attack
    current_attack = config
    print(f"⚠️ Attack Updated: {config}")
    return {"status": "ok", "config": config}

def apply_adversarial_attack(temp_value, config: AttackConfig):
    if config.mode == "None" or config.contamination == 0:
        return temp_value

    # Contamination Check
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

@router.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    print("⏳ Waiting for client connection...")
    await websocket.accept()
    print("✅ Client Connected")
    
    try:
        while True:
            current_time = datetime.now().strftime("%H:%M:%S")
            
            # 1. Base Features
            raw_temp = round(27.0 + random.uniform(-1, 1), 1)
            
            # 2. Apply Attack
            attacked_temp = apply_adversarial_attack(raw_temp, current_attack)
            
            actual = 1150.0 + random.uniform(-20, 20)
            
            # Model Logic Simulation
            # If temp goes up (attacked), capacity goes down
            noise_factor = (attacked_temp - 27.0) * 10 

            data = {
                "timestamp": current_time,
                "actual_ampacity": actual,
                "input_features": {
                    "temp": round(attacked_temp, 2), 
                    "wind": round(22.3 + random.uniform(-2, 2), 1),
                    "ghi": round(433.0 + random.uniform(-10, 10), 0),
                    "wind_dir": 20.0
                },
                "predictions": {
                    "CatBoost_EAT": actual + random.uniform(0, 10), 
                    "CatBoost_Clean": actual - noise_factor,
                    "XGBoost": (actual - noise_factor) - 5,
                    # NEW: LightGBM simulated output (usually behaves similarly to CatBoost Clean)
                    "LightGBM": (actual - noise_factor) - 2 
                },
                "debug_info": {
                    "clean_temp": raw_temp,
                    "attacked_temp": round(attacked_temp, 2)
                }
            }

            await websocket.send_json(data)
            await asyncio.sleep(2.0) 

    except WebSocketDisconnect:
        print("📴 Client disconnected")
    except Exception as e:
        print(f"❌ Error: {e}")
        await websocket.close()