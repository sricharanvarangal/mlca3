"""Unit and API verification tests for data preparation, features, and FastAPI endpoints."""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import main as api_main
from src.data.features import FEATURES, api_row
from src.data.prepare import TARGET, _parse_hour, _parse_hours, prepare_frame


VALID_PAYLOAD = {
    "distance_km": 5.2,
    "delivery_person_age": 29,
    "delivery_person_rating": 4.6,
    "weather_conditions": "Cloudy",
    "road_traffic_density": "High",
    "vehicle_condition": 1,
    "type_of_order": "Meal",
    "type_of_vehicle": "motorcycle",
    "multiple_deliveries": 1,
    "festival": "No",
    "city": "Metropolitian",
    "order_hour": 19,
    "order_day": 5,
    "is_weekend": 1,
}


def test_parse_hours_matches_scalar():
    samples = pd.Series(["21:55", "09:20", "02:15 PM", "12:00 AM", "0.791666667", "1", "nan", "", None, "invalid"])
    vec = _parse_hours(samples)
    scalar = samples.map(_parse_hour)
    pd.testing.assert_series_equal(vec, scalar, check_names=False)
    assert vec.iloc[4] == 19.0
    assert vec.iloc[5] == 0.0


def test_prepare_frame_cleans_and_engineers():
    raw = pd.DataFrame([
        {
            "ID": "1",
            "Delivery_person_ID": "D1",
            "Delivery_person_Age": "30",
            "Delivery_person_Ratings": "4.5",
            "Restaurant_latitude": 12.9716,
            "Restaurant_longitude": 77.5946,
            "Delivery_location_latitude": 12.9816,
            "Delivery_location_longitude": 77.6046,
            "Order_Date": "12-02-2022",
            "Time_Orderd": "19:30",
            "Time_Order_picked": "19:45",
            "Weatherconditions": " Cloudy ",
            "Road_traffic_density": "High",
            "Vehicle_condition": 1,
            "Type_of_order": "Meal",
            "Type_of_vehicle": "motorcycle",
            "multiple_deliveries": 1,
            "Festival": "No",
            "City": "Urban",
            "Time_taken (min)": 25,
        },
        {
            "ID": "1",
            "Delivery_person_ID": "D1",
            "Delivery_person_Age": "30",
            "Delivery_person_Ratings": "4.5",
            "Restaurant_latitude": 12.9716,
            "Restaurant_longitude": 77.5946,
            "Delivery_location_latitude": 12.9816,
            "Delivery_location_longitude": 77.6046,
            "Order_Date": "12-02-2022",
            "Time_Orderd": "19:30",
            "Time_Order_picked": "19:45",
            "Weatherconditions": " Cloudy ",
            "Road_traffic_density": "High",
            "Vehicle_condition": 1,
            "Type_of_order": "Meal",
            "Type_of_vehicle": "motorcycle",
            "multiple_deliveries": 1,
            "Festival": "No",
            "City": "Urban",
            "Time_taken (min)": 25,
        },
        {
            "ID": "3",
            "Delivery_person_ID": "D3",
            "Delivery_person_Age": "30",
            "Delivery_person_Ratings": "4.5",
            "Restaurant_latitude": 0.0,
            "Restaurant_longitude": 0.0,
            "Delivery_location_latitude": 0.05,
            "Delivery_location_longitude": 0.05,
            "Order_Date": "12-02-2022",
            "Time_Orderd": "19:30",
            "Time_Order_picked": "19:45",
            "Weatherconditions": "Cloudy",
            "Road_traffic_density": "High",
            "Vehicle_condition": 1,
            "Type_of_order": "Meal",
            "Type_of_vehicle": "motorcycle",
            "multiple_deliveries": 1,
            "Festival": "No",
            "City": "Urban",
            "Time_taken (min)": 25,
        },
        {
            "ID": "4",
            "Delivery_person_ID": "D4",
            "Delivery_person_Age": "30",
            "Delivery_person_Ratings": "4.5",
            "Restaurant_latitude": -27.16,
            "Restaurant_longitude": 78.05,
            "Delivery_location_latitude": 27.23,
            "Delivery_location_longitude": 78.12,
            "Order_Date": "12-02-2022",
            "Time_Orderd": "19:30",
            "Time_Order_picked": "19:45",
            "Weatherconditions": "Cloudy",
            "Road_traffic_density": "High",
            "Vehicle_condition": 1,
            "Type_of_order": "Meal",
            "Type_of_vehicle": "motorcycle",
            "multiple_deliveries": 1,
            "Festival": "No",
            "City": "Urban",
            "Time_taken (min)": 25,
        },
    ])
    cleaned, counts = prepare_frame(raw)
    assert len(cleaned) == 1
    assert counts["duplicates_removed"] == 1
    assert counts["invalid_target_or_coordinates_removed"] == 2
    assert cleaned.loc[0, "order_hour"] == 19.0
    assert cleaned.loc[0, "is_peak_hour"] == 1.0
    assert cleaned.loc[0, "is_festival"] == 0.0
    assert cleaned.loc[0, "Weatherconditions"] == "Cloudy"
    assert cleaned.loc[0, TARGET] == 25


def test_api_row_contract():
    row = api_row(VALID_PAYLOAD)
    assert set(row.keys()) == set(FEATURES)
    assert row["is_festival"] == 0.0
    assert row["is_peak_hour"] == 1.0


def test_api_endpoints_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(api_main, "DB_PATH", tmp_path / "test_predictions.sqlite3")
    client = TestClient(api_main.app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_loaded"] is True
    assert client.get("/health").status_code == 200

    # Verify CORS allows both localhost and 127.0.0.1
    cors_resp = client.options(
        "/api/health",
        headers={"Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "GET"},
    )
    assert cors_resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

    info = client.get("/api/model-info")
    assert info.status_code == 200
    assert info.json()["model_name"]
    assert len(info.json().get("comparison", [])) == 8

    summary = client.get("/api/analytics/summary")
    assert summary.status_code == 200
    assert summary.json()["available"] is True
    assert summary.json()["records"] == 41513

    dist = client.get("/api/analytics/distributions")
    assert dist.status_code == 200
    assert dist.json()["available"] is True
    assert "traffic" in dist.json()

    pred = client.post("/api/predict", json=VALID_PAYLOAD)
    assert pred.status_code == 200
    assert pred.json()["success"] is True
    assert pred.json()["predicted_time_minutes"] > 0
    assert pred.json()["estimation_mode"] == "hybrid_ml_calibrated"
    assert pred.json()["warning"] is None
    assert client.post("/predict", json=VALID_PAYLOAD).status_code == 200

    # Verify realistic monotonic scaling: 5 km < 9 km < 20 km
    p5 = client.post("/api/predict", json=dict(VALID_PAYLOAD, distance_km=5.0)).json()["predicted_time_minutes"]
    p9 = client.post("/api/predict", json=dict(VALID_PAYLOAD, distance_km=9.0)).json()["predicted_time_minutes"]
    p20 = client.post("/api/predict", json=dict(VALID_PAYLOAD, distance_km=20.0)).json()["predicted_time_minutes"]
    assert p9 - p5 >= 5.0
    assert p20 - p9 >= 15.0

    extrap = client.post("/api/predict", json=dict(VALID_PAYLOAD, distance_km=25.0))
    assert extrap.status_code == 200
    assert extrap.json()["warning"] is not None

    batch = client.post("/api/predict/batch", json=[VALID_PAYLOAD, VALID_PAYLOAD])
    assert batch.status_code == 200
    assert len(batch.json()["predictions"]) == 2

    hist = client.get("/api/history")
    assert hist.status_code == 200
    assert len(hist.json()["items"]) == 8

    bad_festival = dict(VALID_PAYLOAD, festival="Maybe")
    assert client.post("/api/predict", json=bad_festival).status_code == 422

    bad_distance = dict(VALID_PAYLOAD, distance_km=0)
    assert client.post("/api/predict", json=bad_distance).status_code == 422

    too_far = dict(VALID_PAYLOAD, distance_km=51)
    assert client.post("/api/predict", json=too_far).status_code == 422
