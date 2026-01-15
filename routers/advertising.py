from fastapi.routing import APIRouter
from fastapi import Depends, Request
from sqlmodel import Session
from pathlib import Path
import joblib
from typing import Optional

from models import Advertising, RequestAdvertising
from database import get_db

router = APIRouter()

# -------------------------------------------------
# LAZY GLOBAL (CRITICAL)
# -------------------------------------------------
_advertising_model: Optional[object] = None

# ---------- MODEL PATH (Docker SAFE) ----------
MODEL_PATH = Path("/app/saved_models_ml/advertising_model.pkl")


def get_advertising_model():
    """
    Lazy-load advertising model.
    This MUST NOT run at import time.
    """
    global _advertising_model

    if _advertising_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

        _advertising_model = joblib.load(MODEL_PATH)

    return _advertising_model


# ---------- PREDICTION ----------
def make_advertising_prediction(input_data: RequestAdvertising) -> float:
    model = get_advertising_model()

    data = [[
        input_data.tv,
        input_data.radio,
        input_data.newspaper
    ]]

    prediction = model.predict(data)
    return float(prediction[0])


# ---------- DB INSERT ----------
def insert_advertising(
    request: RequestAdvertising,
    prediction: float,
    client_ip: str,
    db: Session
):
    record = Advertising(
        tv=request.tv,
        radio=request.radio,
        newspaper=request.newspaper,
        prediction=prediction,
        client_ip=client_ip
    )

    db.add(record)
    db.commit()
    db.refresh(record)
    return record


# ---------- API ENDPOINT ----------
@router.post("/prediction/advertising")
def predict_advertising(
    request: RequestAdvertising,
    fastapi_req: Request,
    db: Session = Depends(get_db)
):
    prediction = make_advertising_prediction(request)

    record = insert_advertising(
        request=request,
        prediction=prediction,
        client_ip=fastapi_req.client.host if fastapi_req.client else "unknown",
        db=db
    )

    return {
        "prediction": prediction,
        "db_record_id": record.id
    }
