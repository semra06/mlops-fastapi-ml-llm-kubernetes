from fastapi import APIRouter, Depends, Request, HTTPException
from sqlmodel import Session
from typing import Tuple
from pathlib import Path

import joblib
import numpy as np

from database import get_db
from models import RequestIris, Iris

router = APIRouter()

# -------------------------------------------------
# PATH CONFIG (CRITICAL)
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "saved_models_ml" / "01.knn_with_iris_dataset.pkl"
ENCODER_PATH = BASE_DIR / "saved_models_ml" / "02.iris_label_encoder.pkl"

# -------------------------------------------------
# LAZY GLOBALS (THREAD-SAFE ENOUGH FOR K8s)
# -------------------------------------------------
_iris_model = None
_iris_encoder = None


def get_iris_assets() -> Tuple[object, object]:
    """
    Lazy-load Iris model and encoder.
    Loaded only once per pod.
    """
    global _iris_model, _iris_encoder

    try:
        if _iris_model is None:
            _iris_model = joblib.load(MODEL_PATH)

        if _iris_encoder is None:
            _iris_encoder = joblib.load(ENCODER_PATH)

    except Exception as e:
        raise RuntimeError(
            f"Iris model/encoder load failed: {str(e)}"
        )

    return _iris_model, _iris_encoder


# -------------------------------------------------
# Prediction logic
# -------------------------------------------------
def make_iris_prediction(input_data: RequestIris):
    model, encoder = get_iris_assets()

    data = np.array(
        [[
            input_data.SepalLengthCm,
            input_data.SepalWidthCm,
            input_data.PetalLengthCm,
            input_data.PetalWidthCm
        ]],
        dtype=np.float64
    )

    probs = model.predict_proba(data)
    class_idx = probs.argmax(axis=1)

    prediction = int(class_idx[0])        # numpy.int64 -> int
    confidence = float(probs.max())        # numpy.float -> float


    return prediction, confidence


# -------------------------------------------------
# Insert prediction into database
# -------------------------------------------------
def insert_iris(
    request: RequestIris,
    prediction: str,
    confidence: float,
    client_ip: str,
    db: Session
):
    record = Iris(
        sepal_length=request.SepalLengthCm,
        sepal_width=request.SepalWidthCm,
        petal_length=request.PetalLengthCm,
        petal_width=request.PetalWidthCm,
        prediction=prediction,
        confidence=confidence,
        client_ip=client_ip
    )

    db.add(record)
    db.commit()
    db.refresh(record)
    return record


# -------------------------------------------------
# API endpoint
# -------------------------------------------------
@router.post("/prediction/iris", tags=["ML"])
def predict_iris(
    request: RequestIris,
    fastapi_req: Request,
    db: Session = Depends(get_db)
):
    try:
        prediction, confidence = make_iris_prediction(request)

        record = insert_iris(
            request=request,
            prediction=prediction,
            confidence=confidence,
            client_ip=fastapi_req.client.host if fastapi_req.client else "unknown",
            db=db
        )

        return {
            "prediction": prediction,
            "confidence": confidence,
            "db_record_id": record.id
        }

    except Exception as e:
        # IMPORTANT: never leak stacktrace to client
        raise HTTPException(
            status_code=500,
            detail=f"Iris prediction failed: {str(e)}"
        )
