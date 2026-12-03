"""Shared feature contract for training data and API requests."""
FEATURES = [
    "Delivery_person_Age", "Delivery_person_Ratings", "distance_km", "Weatherconditions",
    "Road_traffic_density", "Vehicle_condition", "Type_of_order", "Type_of_vehicle",
    "multiple_deliveries", "is_festival", "City", "order_hour", "order_day",
    "is_weekend", "is_peak_hour",
]
CATEGORICAL = ["Weatherconditions", "Road_traffic_density", "Type_of_order", "Type_of_vehicle", "City"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]


def api_row(record: dict) -> dict:
    """Map stable API field names onto the training feature contract."""
    mapping = {
        "delivery_person_age": "Delivery_person_Age", "delivery_person_rating": "Delivery_person_Ratings",
        "weather_conditions": "Weatherconditions", "road_traffic_density": "Road_traffic_density",
        "vehicle_condition": "Vehicle_condition", "type_of_order": "Type_of_order",
        "type_of_vehicle": "Type_of_vehicle", "multiple_deliveries": "multiple_deliveries",
        "festival": "is_festival", "city": "City", "order_hour": "order_hour",
        "order_day": "order_day", "is_weekend": "is_weekend", "distance_km": "distance_km",
    }
    result = {dest: record[src] for src, dest in mapping.items() if src != "festival"}
    festival = str(record["festival"]).strip().lower()
    if festival not in {"yes", "no", "1", "0", "true", "false"}:
        raise ValueError("festival must be Yes or No")
    result["is_festival"] = float(festival in {"yes", "1", "true"})
    result["is_peak_hour"] = float(11 <= record["order_hour"] < 15 or 18 <= record["order_hour"] < 22)
    return result
