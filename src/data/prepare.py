"""Inspect and prepare the real delivery CSV for downstream modeling."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "processed" / "deliveries_cleaned.csv"
TARGET = "Time_taken (min)"


class DatasetError(ValueError):
    """Raised when the supplied dataset cannot be prepared safely."""


def find_dataset(input_path: str | Path | None = None) -> Path:
    if input_path:
        path = Path(input_path)
        path = path if path.is_absolute() else ROOT / path
        if not path.is_file():
            raise DatasetError(f"Dataset file not found: {path}. Download the real CSV and place it in data/raw/.")
        return path
    candidates = sorted(RAW_DIR.glob("*.csv")) if RAW_DIR.exists() else []
    if not candidates:
        raise DatasetError("No dataset CSV found in data/raw/. Download the Kaggle dataset and place its CSV there; no substitute data is generated.")
    if len(candidates) > 1:
        raise DatasetError("Multiple CSV files found in data/raw/. Specify the intended file with --input.")
    return candidates[0]


def _canonical(name: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())
    aliases = {
        "timetakenmin": TARGET, "deliverypersonage": "Delivery_person_Age",
        "deliverypersonratings": "Delivery_person_Ratings", "restaurantlatitude": "Restaurant_latitude",
        "restaurantlongitude": "Restaurant_longitude", "deliverylocationlatitude": "Delivery_location_latitude",
        "deliverylocationlongitude": "Delivery_location_longitude", "orderdate": "Order_Date",
        "timeorderd": "Time_Orderd", "timeorder": "Time_Orderd", "timeorderpicked": "Time_Order_picked",
        "weatherconditions": "Weatherconditions", "roadtrafficdensity": "Road_traffic_density",
        "vehiclecondition": "Vehicle_condition", "typeoforder": "Type_of_order", "typeofvehicle": "Type_of_vehicle",
        "multipledeliveries": "multiple_deliveries", "festival": "Festival", "city": "City",
        "id": "ID", "deliverypersonid": "Delivery_person_ID",
    }
    return aliases.get(key, str(name).strip())


def inspect_frame(df: pd.DataFrame) -> None:
    print(f"Shape: {df.shape}")
    print("Columns:", list(df.columns))
    print("Dtypes:\n", df.dtypes.to_string())
    print("Missing values:\n", df.isna().sum().to_string())
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("Sample records:\n", df.head(5).to_string(index=False))


def _parse_hour(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text or text.lower() in {"nan", "null", "none"}:
        return np.nan
    parsed = pd.to_datetime(text, format="%H:%M", errors="coerce")
    if pd.isna(parsed):
        parsed = pd.to_datetime(text, format="%I:%M %p", errors="coerce")
    if not pd.isna(parsed):
        return float(parsed.hour)
    try:
        frac = float(text)
        if 0.0 <= frac <= 1.0:
            return float(int(np.floor(frac * 24.0 + 1e-4)) % 24)
    except ValueError:
        pass
    return np.nan


def _parse_hours(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    text = text.mask(text.str.lower().isin(["", "nan", "null", "none"]))
    parsed = pd.to_datetime(text, format="%H:%M", errors="coerce")
    missing = parsed.isna() & text.notna()
    if missing.any():
        parsed = parsed.where(~missing, pd.to_datetime(text[missing], format="%I:%M %p", errors="coerce"))
    hours = parsed.dt.hour.astype("float")
    still_missing = hours.isna() & text.notna()
    if still_missing.any():
        frac = pd.to_numeric(text[still_missing], errors="coerce")
        valid_frac = frac.between(0.0, 1.0)
        frac_hours = (np.floor(frac[valid_frac] * 24.0 + 1e-4) % 24).astype("float")
        hours.loc[frac_hours.index] = frac_hours
    return hours


def haversine_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    """Approximate great-circle distance; this is not a road-route distance."""
    lat1r, lon1r, lat2r, lon2r = map(np.radians, [lat1.astype(float), lon1.astype(float), lat2.astype(float), lon2.astype(float)])
    dlat, dlon = lat2r - lat1r, lon2r - lon1r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return pd.Series(6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))), index=lat1.index)


def prepare_frame(source: pd.DataFrame, peak_hours: tuple[tuple[int, int], ...] = ((11, 15), (18, 22))) -> tuple[pd.DataFrame, dict[str, int]]:
    df = source.copy()
    df.columns = [_canonical(c) for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise DatasetError("Column normalization created duplicate column names; inspect and resolve the source headers.")
    required = [TARGET, "Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"]
    missing_cols = [c for c in required if c not in df]
    if missing_cols:
        raise DatasetError(f"Required columns missing from actual CSV: {missing_cols}. Found: {list(df.columns)}")
    before = len(df)
    df = df.drop_duplicates().copy()
    duplicate_count = before - len(df)
    numeric = [TARGET, "Delivery_person_Age", "Delivery_person_Ratings", "Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude", "Vehicle_condition", "multiple_deliveries"]
    for col in numeric:
        if col in df:
            df[col] = pd.to_numeric(df[col].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
    valid = df[TARGET].notna() & (df[TARGET] > 0)
    for col, low, high in [("Restaurant_latitude", -90, 90), ("Delivery_location_latitude", -90, 90), ("Restaurant_longitude", -180, 180), ("Delivery_location_longitude", -180, 180)]:
        valid &= df[col].between(low, high)
    # Drop placeholder (0, 0) coordinates that act as missing-location sentinels.
    valid &= ~((df["Restaurant_latitude"] == 0) & (df["Restaurant_longitude"] == 0))
    valid &= ~((df["Delivery_location_latitude"] == 0) & (df["Delivery_location_longitude"] == 0))
    distances = haversine_km(df.Restaurant_latitude, df.Restaurant_longitude, df.Delivery_location_latitude, df.Delivery_location_longitude)
    # Drop corrupted sign-flipped coordinates that produce implausible (> 50 km) city deliveries.
    valid &= distances.between(0, 50)
    invalid_count = int((~valid).sum())
    df = df.loc[valid].copy()
    if "Delivery_person_Ratings" in df:
        df.loc[~df["Delivery_person_Ratings"].between(1, 5), "Delivery_person_Ratings"] = np.nan
    if "Delivery_person_Age" in df:
        df.loc[~df["Delivery_person_Age"].between(18, 80), "Delivery_person_Age"] = np.nan
    for col in df.select_dtypes(include="object").columns:
        val = df[col].astype("string").str.strip()
        val = val.mask(val.str.lower().isin(["", "nan", "null", "none", "nan "]))
        # Use conventional np.nan, which sklearn imputers can safely consume.
        df[col] = val.astype(object).where(val.notna(), np.nan)
    df["distance_km"] = distances.loc[df.index]
    if "Time_Orderd" not in df:
        df["Time_Orderd"] = np.nan
    df["order_hour"] = _parse_hours(df["Time_Orderd"])
    if "Order_Date" in df:
        dates = pd.to_datetime(df.Order_Date, errors="coerce", dayfirst=True)
        df["order_day"] = dates.dt.dayofweek.astype("float")
        df["is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype("float").where(dates.notna())
    else:
        df["order_day"] = np.nan
        df["is_weekend"] = np.nan
    df["is_peak_hour"] = df.order_hour.map(lambda h: float(any(start <= h < end for start, end in peak_hours)) if pd.notna(h) else np.nan)
    if "Festival" in df:
        festival = df.Festival.astype("string").str.strip().str.lower()
        df["is_festival"] = festival.map({"yes": 1.0, "1": 1.0, "true": 1.0, "no": 0.0, "0": 0.0, "false": 0.0})
    else:
        df["is_festival"] = np.nan
    # Keep engineered coordinates out of the model-ready output; keep target for supervised learning.
    excluded = {"ID", "Delivery_person_ID", "Time_Order_picked", "Time_Orderd", "Order_Date", "Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"}
    df = df.drop(columns=[c for c in excluded if c in df])
    return df.reset_index(drop=True), {"duplicates_removed": duplicate_count, "invalid_target_or_coordinates_removed": invalid_count}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Explicit source CSV path; defaults to the only CSV in data/raw/")
    parser.add_argument("--inspect-only", action="store_true", help="Print source inspection and skip transformation/output")
    parser.add_argument("--output", default=str(OUT_PATH), help="Output processed CSV path")
    args = parser.parse_args()
    try:
        path = find_dataset(args.input)
        print(f"Reading real dataset: {path}")
        source = pd.read_csv(path)
        inspect_frame(source)
        if args.inspect_only:
            return 0
        prepared, counts = prepare_frame(source)
        print(f"Rows after cleaning: {len(prepared)}; {counts}")
        print("Prepared columns:", list(prepared.columns))
        print("Remaining missing values:\n", prepared.isna().sum().to_string())
        output = Path(args.output)
        output = output if output.is_absolute() else ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        prepared.to_csv(output, index=False)
        print(f"Wrote {len(prepared)} real-data rows to {output}")
        return 0
    except (DatasetError, pd.errors.ParserError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
