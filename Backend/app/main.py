from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import stream, model_selection
from app.services.data_loader import data_manager
from app.services.model_manager import model_manager

app = FastAPI(title="DLR Neural Core")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(stream.router)
app.include_router(model_selection.router)

@app.on_event("startup")
def on_startup():
    print(">>> SERVER STARTING <<<")
    # 1. Load Data
    data_manager.load_data()
    # 2. Load Models (Including EAT Ensemble)
    model_manager.load_models()
    print(">>> SYSTEM READY <<<")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)