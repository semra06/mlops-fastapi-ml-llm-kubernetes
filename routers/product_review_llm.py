import os
import json
from typing import List
from datetime import datetime

from fastapi.routing import APIRouter
from fastapi import Depends
from sqlmodel import Session

from langchain.chat_models import init_chat_model
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import ChatPromptTemplate

from models import AnalyzedReview, ProductReview, ProductReviewRate
from database import get_db

router = APIRouter(prefix="/product-review", tags=["LLM"])

# -------------------------------------------------
# LAZY LLM INITIALIZATION (Kubernetes safe)
# -------------------------------------------------
_llm = None
_parser = None
_prompt = None


def get_llm_chain():
    global _llm, _parser, _prompt

    if _llm is None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY environment variable is not set")

        _llm = init_chat_model(
            model="gemini-2.5-flash-lite",
            model_provider="google_genai",
            google_api_key=api_key,
            max_tokens=500
        )

        _parser = PydanticOutputParser(pydantic_object=ProductReview)

        _prompt = ChatPromptTemplate.from_messages([
            ("system", "Analyze the product review and return structured JSON."),
            ("user", "{review}\n\n{format_instructions}")
        ])

    return _llm, _prompt, _parser


def save_review_analysis(
    user_info: str,
    review: str,
    product: str,
    rate: int,
    sentiment: str,
    key_points: List[str],
    db: Session
) -> ProductReviewRate:
    key_points_json = json.dumps(key_points) if key_points else None

    record = ProductReviewRate(
        user_info=user_info,
        review=review,
        product=product,
        rate=rate,
        sentiment=sentiment,
        key_points=key_points_json,
        created_at=datetime.utcnow()
    )

    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.post("/analyze")
def analyze_review(
    request: AnalyzedReview,
    db: Session = Depends(get_db)
):
    llm, prompt, parser = get_llm_chain()

    chain = prompt | llm | parser

    structured: ProductReview = chain.invoke({
        "review": request.review,
        "format_instructions": parser.get_format_instructions()
    })

    record = save_review_analysis(
        user_info=request.user,
        review=request.review,
        product=request.product,
        rate=structured.rating,
        sentiment=structured.sentiment,
        key_points=structured.key_points,
        db=db
    )

    return {
        "product": record.product,
        "sentiment": record.sentiment,
        "rate": record.rate,
        "key_points": structured.key_points
    }
