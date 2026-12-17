from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import HeartInput, PredictionOut

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "heart_model.joblib"
FEATURES = list(HeartInput.model_fields.keys())

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")

from fastapi.responses import RedirectResponse

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

model = None
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    pass  # /health will report this


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok"}


@app.get("/info")
def info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    final_step = model.steps[-1][1] if hasattr(model, "steps") else model
    return {
        "model_type": type(final_step).__name__,
        "pipeline": [name for name, _ in getattr(model, "steps", [])],
        "features": FEATURES,
        "n_features": len(FEATURES),
        "target": "heart_disease (true = presence)",
    }


@app.post("/predict", response_model=PredictionOut)
def predict(payload: HeartInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    X = pd.DataFrame([payload.model_dump()])[FEATURES]
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][1])
    return PredictionOut(heart_disease=bool(pred), probability=round(proba, 4))
