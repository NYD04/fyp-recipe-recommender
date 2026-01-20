"""
FastAPI backend for the recipe recommender.

Run locally:
  python -m uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from recipe_recommender import SimpleRecipeRecommender


MODEL_PATH = "trained_recipe_model.pkl"


app = FastAPI(title="Recipe Recommender API", version="1.0.0")

# For Flutter apps, CORS isn't typically needed in release (mobile apps aren't browsers),
# but enabling it helps during web testing/debugging.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecommendRequest(BaseModel):
    ingredients: str = Field(..., description="Comma-separated ingredients from the user")
    top_n: int = Field(5, ge=1, le=50)
    max_time: Optional[int] = Field(None, ge=1, description="Max cooking time in minutes")
    max_complexity: Optional[int] = Field(None, ge=0, le=5)
    min_rating: Optional[float] = Field(None, ge=0, le=5)


class RecommendItem(BaseModel):
    recipe_name: str
    rating: Optional[float] = None
    total_time: Optional[float] = None
    servings: Optional[Any] = None
    complexity: Optional[Any] = None
    nutrition: Optional[Any] = None
    matched_ingredients: List[str]
    missing_ingredients: List[str]


class RecommendResponse(BaseModel):
    count: int
    results: List[RecommendItem]


_recommender: Optional[SimpleRecipeRecommender] = None


def _get_recommender() -> SimpleRecipeRecommender:
    global _recommender
    if _recommender is None:
        _recommender = SimpleRecipeRecommender.load_model(MODEL_PATH)
    return _recommender


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(payload: RecommendRequest) -> RecommendResponse:
    recommender = _get_recommender()

    # Build filters only if provided
    filters: Dict[str, Any] = {}
    if payload.max_time is not None:
        filters["max_time"] = payload.max_time
    if payload.max_complexity is not None:
        filters["max_complexity"] = payload.max_complexity
    if payload.min_rating is not None:
        filters["min_rating"] = payload.min_rating

    results = recommender.find_recipes(
        payload.ingredients,
        top_n=payload.top_n,
        filters=filters if filters else None,
    )

    if results is None or len(results) == 0:
        return RecommendResponse(count=0, results=[])

    user_words = set(recommender.preprocess_user_input(payload.ingredients).split())

    out: List[RecommendItem] = []
    for _, row in results.iterrows():
        matched: List[str] = []
        missing: List[str] = []

        # Prefer phrase-level cleaned ingredients
        if "ingredients_cleaned" in row and isinstance(row["ingredients_cleaned"], list):
            recipe_phrases = row["ingredients_cleaned"]
            for phrase in recipe_phrases:
                phrase_words = set(str(phrase).split())
                if phrase_words & user_words:
                    matched.append(str(phrase))
                else:
                    missing.append(str(phrase))
        elif "ingredients_text" in row and isinstance(row["ingredients_text"], str):
            recipe_words = set(row["ingredients_text"].split())
            matched = sorted(recipe_words.intersection(user_words))
            missing = sorted(recipe_words - user_words)

        # Nutrition: prefer parsed if exists, else raw column
        nutrition_val: Any = None
        if "nutrition_parsed" in row and isinstance(row["nutrition_parsed"], list) and len(row["nutrition_parsed"]) > 0:
            nutrition_val = row["nutrition_parsed"]
        elif "nutrition" in row and not pd.isna(row["nutrition"]):
            nutrition_val = row["nutrition"]

        out.append(
            RecommendItem(
                recipe_name=str(row.get("recipe_name", "Unnamed Recipe")),
                rating=None if ("rating" not in row or pd.isna(row.get("rating"))) else float(row.get("rating")),
                total_time=None if ("total_time" not in row or pd.isna(row.get("total_time"))) else float(row.get("total_time")),
                servings=None if ("servings" not in row or pd.isna(row.get("servings"))) else row.get("servings"),
                complexity=None if ("complexity" not in row or pd.isna(row.get("complexity"))) else row.get("complexity"),
                nutrition=nutrition_val,
                matched_ingredients=matched,
                missing_ingredients=missing,
            )
        )

    return RecommendResponse(count=len(out), results=out)

