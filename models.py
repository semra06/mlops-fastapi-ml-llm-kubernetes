"""
Database and request/response models using SQLModel
"""

from datetime import datetime
from typing import Optional, List, Literal
from sqlmodel import SQLModel, Field


# =================================================
# DATABASE TABLES (Prediction Results)
# =================================================

class Advertising(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    tv: float
    radio: float
    newspaper: float
    prediction: float
    client_ip: str
    prediction_time: datetime = Field(
        default_factory=datetime.utcnow,
        nullable=False
    )


class Iris(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float
    prediction: str
    confidence: float
    client_ip: str
    prediction_time: datetime = Field(
        default_factory=datetime.utcnow,
        nullable=False
    )


class ProductReviewRate(SQLModel, table=True):
    __tablename__ = "product_review_rates"

    id: Optional[int] = Field(default=None, primary_key=True)
    user_info: str
    product: str
    review: str
    rate: Optional[int]

    # DB tarafında Literal KULLANILMAZ
    sentiment: Optional[str]

    # LLM key points JSON string olarak saklanır
    key_points: Optional[str] = Field(
        description="JSON encoded list of key points"
    )

    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        nullable=False
    )


class TensorflowPrediction(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    text: str
    sentiment: str
    confidence: float
    client_ip: str
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        nullable=False
    )


# =================================================
# LLM STRUCTURED OUTPUT MODELS (API ONLY)
# =================================================

class ProductReview(SQLModel):
    rating: Optional[int] = Field(
        ge=1,
        le=5,
        description="Product rating between 1 and 5"
    )
    sentiment: Literal["positive", "negative"]
    key_points: List[str]

    class Config:
        json_schema_extra = {
            "example": {
                "rating": 4,
                "sentiment": "positive",
                "key_points": [
                    "good quality",
                    "fast delivery"
                ]
            }
        }


class AnalyzedReview(SQLModel):
    user: str
    product: str
    review: str

    class Config:
        json_schema_extra = {
            "example": {
                "user": "john_doe",
                "product": "Wireless Headphones XYZ",
                "review": "Amazing sound quality but battery life is short."
            }
        }


# =================================================
# REQUEST MODELS
# =================================================

class RequestIris(SQLModel):
    SepalLengthCm: float
    SepalWidthCm: float
    PetalLengthCm: float
    PetalWidthCm: float

    class Config:
        json_schema_extra = {
            "example": {
                "SepalLengthCm": 5.1,
                "SepalWidthCm": 3.5,
                "PetalLengthCm": 1.4,
                "PetalWidthCm": 0.2
            }
        }


class RequestAdvertising(SQLModel):
    tv: float
    radio: float
    newspaper: float

    class Config:
        json_schema_extra = {
            "example": {
                "tv": 230.1,
                "radio": 37.8,
                "newspaper": 69.2
            }
        }


class RequestText(SQLModel):
    text: str

    class Config:
        json_schema_extra = {
            "example": {
                "text": "The product quality is terrible and I regret buying it."
            }
        }
