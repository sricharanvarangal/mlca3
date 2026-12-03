"""Hybrid ML baseline + urban two-wheeler speed calibration for delivery duration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.data.features import api_row

ANCHOR_DISTANCE_KM = 5.0
MIN_PREP_HANDOVER_MINUTES = 7.0

# Representative Indian urban two-wheeler speeds (km/h) by traffic tier.
TRAFFIC_SPEED_KMH: dict[str, float] = {
    "low": 32.0,
    "medium": 26.0,
    "high": 21.0,
    "jam": 17.0,
}

VEHICLE_SPEED_FACTOR: dict[str, float] = {
    "motorcycle": 1.00,
    "scooter": 0.95,
    "electric_scooter": 0.90,
    "bicycle": 0.55,
}

WEATHER_SPEED_FACTOR: dict[str, float] = {
    "sunny": 1.00,
    "cloudy": 0.97,
    "windy": 0.95,
    "fog": 0.88,
    "sandstorms": 0.86,
    "stormy": 0.82,
}

CITY_SPEED_FACTOR: dict[str, float] = {
    "urban": 1.03,
    "metropolitian": 0.98,
    "metropolitan": 0.98,
    "semi-urban": 0.92,
}


@dataclass(frozen=True)
class HybridEstimate:
    """Decomposed hybrid delivery duration prediction."""

    predicted_time_minutes: float
    ml_baseline_minutes: float
    prep_and_handover_minutes: float
    travel_minutes: float
    estimated_speed_kmh: float


def effective_speed_kmh(record: dict[str, Any]) -> float:
    """Compute effective urban delivery speed (km/h) from traffic, vehicle, weather, and city."""
    traffic = str(record.get("road_traffic_density", "")).strip().lower()
    vehicle = str(record.get("type_of_vehicle", "")).strip().lower()
    weather = str(record.get("weather_conditions", "")).strip().lower()
    city = str(record.get("city", "")).strip().lower()
    cond = int(record.get("vehicle_condition", 1))

    speed = TRAFFIC_SPEED_KMH.get(traffic, 23.0)
    speed *= VEHICLE_SPEED_FACTOR.get(vehicle, 1.0)
    speed *= WEATHER_SPEED_FACTOR.get(weather, 0.96)
    speed *= CITY_SPEED_FACTOR.get(city, 1.0)
    speed *= 0.95 if cond <= 0 else (1.03 if cond >= 2 else 1.0)
    return max(speed, 8.0)


def predict_hybrid_batch(model: Any, records: list[dict[str, Any]]) -> list[HybridEstimate]:
    """Predict delivery times combining the trained ML anchor at 5 km with physical travel scaling."""
    if not records:
        return []
    raw_df = pd.DataFrame([api_row(rec) for rec in records])
    anchor_df = pd.DataFrame([api_row({**rec, "distance_km": ANCHOR_DISTANCE_KM}) for rec in records])
    raw_preds = model.predict(raw_df)
    anchor_preds = model.predict(anchor_df)

    estimates: list[HybridEstimate] = []
    for rec, ml_raw, ml_anchor in zip(records, raw_preds, anchor_preds):
        speed = effective_speed_kmh(rec)
        anchor_travel = (ANCHOR_DISTANCE_KM / speed) * 60.0
        prep = max(MIN_PREP_HANDOVER_MINUTES, float(ml_anchor) - anchor_travel)
        travel = (float(rec["distance_km"]) / speed) * 60.0
        total = prep + travel
        estimates.append(
            HybridEstimate(
                predicted_time_minutes=float(total),
                ml_baseline_minutes=float(ml_raw),
                prep_and_handover_minutes=float(prep),
                travel_minutes=float(travel),
                estimated_speed_kmh=float(speed),
            )
        )
    return estimates
