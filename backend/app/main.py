"""FastAPI service; predictions remain unavailable until real model training."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.data.prepare import find_dataset, prepare_frame, TARGET
from src.models.hybrid import HybridEstimate, predict_hybrid_batch

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "backend" / "models" / "best_model.joblib"
ALT_MODEL_PATH = ROOT / "models" / "model_pipeline.joblib"
PROCESSED_PATH = ROOT / "data" / "processed" / "deliveries_cleaned.csv"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
DB_PATH = ROOT / "backend" / "predictions.sqlite3"
app = FastAPI(title="Food Delivery Time Prediction API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)
try:
    _resolved_model = MODEL_PATH if MODEL_PATH.is_file() else ALT_MODEL_PATH
    MODEL = joblib.load(_resolved_model) if _resolved_model.is_file() else None
except Exception:
    MODEL = None

_ANALYTICS_CACHE: dict[str, object] = {"key": None, "frame": None, "summary": None, "distributions": None}


class DeliveryInput(BaseModel):
    distance_km: float = Field(gt=0, le=50)
    delivery_person_age: float = Field(ge=18, le=80)
    delivery_person_rating: float = Field(ge=1, le=5)
    weather_conditions: str
    road_traffic_density: str
    vehicle_condition: int = Field(ge=0, le=5)
    type_of_order: str
    type_of_vehicle: str
    multiple_deliveries: int = Field(ge=0, le=10)
    festival: str
    city: str
    order_hour: int = Field(ge=0, le=23)
    order_day: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)

    @field_validator("festival")
    @classmethod
    def validate_festival(cls, value: str) -> str:
        if str(value).strip().lower() not in {"yes", "no", "1", "0", "true", "false"}:
            raise ValueError("festival must be Yes or No")
        return value


def _ready():
    if MODEL is None:
        raise HTTPException(503, "No trained model is available. Place the real dataset in data/raw/ and run python scripts/train.py.")


def _connect_db() -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH)
    db.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, created_at TEXT, inputs TEXT, prediction REAL)")
    return db


def _get_analytics_frame() -> pd.DataFrame:
    raw_path = find_dataset()
    raw_stat = raw_path.stat()
    proc_mtime = PROCESSED_PATH.stat().st_mtime_ns if PROCESSED_PATH.is_file() else 0
    cache_key = (str(raw_path), raw_stat.st_mtime_ns, raw_stat.st_size, proc_mtime)
    if _ANALYTICS_CACHE["key"] == cache_key and _ANALYTICS_CACHE["frame"] is not None:
        return _ANALYTICS_CACHE["frame"]  # type: ignore[return-value]
    if PROCESSED_PATH.is_file() and proc_mtime >= raw_stat.st_mtime_ns:
        frame = pd.read_csv(PROCESSED_PATH)
    else:
        frame, _ = prepare_frame(pd.read_csv(raw_path))
    _ANALYTICS_CACHE.update({"key": cache_key, "frame": frame, "summary": None, "distributions": None})
    return frame


def _predict_many(items: list[DeliveryInput]) -> list[HybridEstimate]:
    _ready()
    try:
        estimates = predict_hybrid_batch(MODEL, [item.model_dump() for item in items])
        now = datetime.now(timezone.utc).isoformat()
        with closing(_connect_db()) as db:
            db.executemany(
                "INSERT INTO history (created_at, inputs, prediction) VALUES (?, ?, ?)",
                [(now, item.model_dump_json(), est.predicted_time_minutes) for item, est in zip(items, estimates)],
            )
            db.commit()
        return estimates
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, "Prediction could not be computed using the trained pipeline.") from exc


@app.get("/")
def root():
    return {"project": app.title, "model_loaded": MODEL is not None}


@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.get("/api/model-info")
def model_info():
    path = ROOT / "backend" / "models" / "model_metadata.json"
    if MODEL is None or not path.exists():
        return {"model_loaded": False, "message": "Train with the real dataset to create model metadata."}
    info = json.loads(path.read_text(encoding="utf-8"))
    if COMPARISON_PATH.is_file():
        info["comparison"] = pd.read_csv(COMPARISON_PATH).to_dict("records")
    return info


def _distance_warning(distance_km: float) -> str | None:
    if distance_km > 21.0:
        return "Distance exceeds the 21.0 km maximum in the Zomato dataset; travel time is extrapolated using urban speed calibration."
    return None


def _prediction_payload(item: DeliveryInput, est: HybridEstimate, model_name: str | None) -> dict[str, object]:
    return {
        "success": True,
        "predicted_time_minutes": est.predicted_time_minutes,
        "estimated_time_display": f"{est.predicted_time_minutes:.0f} minutes",
        "model_name": model_name,
        "estimation_mode": "hybrid_ml_calibrated",
        "ml_baseline_minutes": est.ml_baseline_minutes,
        "prep_and_handover_minutes": est.prep_and_handover_minutes,
        "travel_minutes": est.travel_minutes,
        "estimated_speed_kmh": est.estimated_speed_kmh,
        "warning": _distance_warning(item.distance_km),
    }


@app.post("/predict")
@app.post("/api/predict")
def predict(item: DeliveryInput):
    est = _predict_many([item])[0]
    model_name = model_info().get("model_name")
    return _prediction_payload(item, est, model_name)


@app.post("/api/predict/batch")
def predict_batch(items: list[DeliveryInput]):
    _ready()
    if len(items) > 100:
        raise HTTPException(422, "Batch limit is 100 records.")
    if not items:
        return {"predictions": []}
    estimates = _predict_many(items)
    model_name = model_info().get("model_name")
    return {"predictions": [_prediction_payload(item, est, model_name) for item, est in zip(items, estimates)]}


@app.get("/api/history")
def history(limit: int = 50):
    if not DB_PATH.exists():
        return {"items": []}
    with closing(_connect_db()) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM history ORDER BY id DESC LIMIT ?", (min(max(limit, 1), 200),)).fetchall()
    return {"items": [dict(row) for row in rows]}


@app.get("/api/analytics/summary")
def analytics_summary():
    try:
        frame = _get_analytics_frame()
    except Exception:
        return {"available": False, "message": "Place the real source CSV in data/raw/ to enable historical analytics."}
    if _ANALYTICS_CACHE["summary"] is None:
        _ANALYTICS_CACHE["summary"] = {
            "available": True,
            "records": len(frame),
            "average_delivery_minutes": float(frame[TARGET].mean()),
            "median_delivery_minutes": float(frame[TARGET].median()),
        }
    return _ANALYTICS_CACHE["summary"]


@app.get("/api/analytics/distributions")
def analytics_distributions():
    try:
        frame = _get_analytics_frame()
    except Exception:
        return {"available": False, "message": "Historical distributions require the real source CSV."}
    if _ANALYTICS_CACHE["distributions"] is None:
        def means(column):
            return frame.groupby(column, dropna=True)[TARGET].mean().round(2).to_dict() if column in frame else {}
        _ANALYTICS_CACHE["distributions"] = {
            "available": True,
            "delivery_time": frame[TARGET].round().astype(int).value_counts().sort_index().to_dict(),
            "traffic": means("Road_traffic_density"),
            "weather": means("Weatherconditions"),
            "vehicle": means("Type_of_vehicle"),
            "distance": frame[["distance_km", TARGET]].sample(min(1000, len(frame)), random_state=42).to_dict("records"),
        }
    return _ANALYTICS_CACHE["distributions"]
