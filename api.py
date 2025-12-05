# api.py  -- full working example for local dev
# Put this file next to: best_model_tuned.joblib and ais_subset.parquet
# Requirements: fastapi, uvicorn, pandas, numpy, joblib, scikit-learn, pyarrow

import os
import math
from typing import Optional, List, Dict

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --------- config ----------
MODEL_PATH = "best_model_tuned.joblib"
AIS_PARQUET = "ais_subset.parquet"

FEATURE_COLS = [
    "mean_speed",
    "max_speed",
    "std_speed",
    "mean_speed_change",
    "mean_heading",
    "std_heading",
    "mean_turn_angle",
    "total_distance",
    "net_displacement",
    "displacement_ratio",
]

# --------- helpers ----------
def haversine(lat1, lon1, lat2, lon2):
    """meters"""
    R = 6371e3
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

def circular_mean_std(deg_array):
    """Compute circular mean and circular std (in degrees) for array of angles in degrees."""
    if len(deg_array) == 0:
        return (np.nan, np.nan)
    rad = np.deg2rad(deg_array)
    sin_sum = np.nanmean(np.sin(rad))
    cos_sum = np.nanmean(np.cos(rad))
    mean_angle = np.rad2deg(math.atan2(sin_sum, cos_sum)) % 360
    R = np.sqrt(sin_sum**2 + cos_sum**2)
    circ_std = np.rad2deg(np.sqrt(-2 * np.log(np.clip(R, 1e-12, 1.0))))
    return (float(mean_angle), float(circ_std))

def compute_features_for_ship(df_ship: pd.DataFrame, fill_heading=True) -> dict:
    """Compute robust trajectory features for a single ship DataFrame."""
    if df_ship is None or df_ship.empty:
        return {c: np.nan for c in FEATURE_COLS}

    df = df_ship.copy()

    # normalize speed column
    for cand in ["sog", "speed", "speed_knots", "speed_over_ground"]:
        if cand in df.columns:
            df["speed"] = pd.to_numeric(df[cand], errors="coerce")
            break
    # normalize lat/lon
    for cand in ["lat", "latitude"]:
        if cand in df.columns:
            df["lat"] = pd.to_numeric(df[cand], errors="coerce")
            break
    for cand in ["lon", "lng", "longitude"]:
        if cand in df.columns:
            df["lon"] = pd.to_numeric(df[cand], errors="coerce")
            break
    # normalize heading
    if "heading" not in df.columns:
        for cand in ["hdg", "true_heading"]:
            if cand in df.columns:
                df["heading"] = pd.to_numeric(df[cand], errors="coerce")
                break
    else:
        df["heading"] = pd.to_numeric(df["heading"], errors="coerce")

    # timestamp normalization
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    elif "base_date_time" in df.columns:
        df["timestamp"] = pd.to_datetime(df["base_date_time"], errors="coerce")

    # drop rows missing coordinates
    if "lat" not in df.columns or "lon" not in df.columns:
        return {c: np.nan for c in FEATURE_COLS}
    df = df.dropna(subset=["lat", "lon"])
    if df.shape[0] < 2:
        return {c: np.nan for c in FEATURE_COLS}

    # sort
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        df = df.sort_values("timestamp").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # fill heading conservatively
    if fill_heading and "heading" in df.columns:
        df["heading"] = df["heading"].interpolate(method="linear", limit_direction="both", limit=4)
        df["heading"] = df["heading"].fillna(method="ffill").fillna(method="bfill")

    speeds = df["speed"].fillna(0).astype(float).to_numpy()
    headings_arr = df["heading"].dropna().astype(float).to_numpy() if "heading" in df.columns else np.array([])

    total_distance = 0.0
    net_displacement = 0.0
    speed_changes = []
    turn_angles = []

    lats = df["lat"].to_numpy()
    lons = df["lon"].to_numpy()

    for i in range(1, len(df)):
        lat0, lon0 = lats[i-1], lons[i-1]
        lat1, lon1 = lats[i], lons[i]
        d = haversine(lat0, lon0, lat1, lon1)
        total_distance += d
        if i == len(df)-1:
            net_displacement = haversine(lats[0], lons[0], lat1, lon1)

        # convert knots->m/s if speeds are knots (assume knots)
        s0 = float(speeds[i-1]) * 0.514444
        s1 = float(speeds[i]) * 0.514444
        speed_changes.append(abs(s1 - s0))

        h0 = df.loc[i-1, "heading"] if "heading" in df.columns else np.nan
        h1 = df.loc[i,   "heading"] if "heading" in df.columns else np.nan
        if not pd.isna(h0) and not pd.isna(h1):
            diff = abs((h1 - h0 + 180) % 360 - 180)
            turn_angles.append(diff)

    features = {}
    features["mean_speed"] = float(np.nanmean(speeds)) if len(speeds) > 0 else np.nan
    features["max_speed"] = float(np.nanmax(speeds)) if len(speeds) > 0 else np.nan
    features["std_speed"] = float(np.nanstd(speeds)) if len(speeds) > 0 else np.nan
    features["mean_speed_change"] = float(np.nanmean(speed_changes)) if len(speed_changes) > 0 else np.nan

    mean_h, std_h = circular_mean_std(headings_arr)
    features["mean_heading"] = mean_h
    features["std_heading"] = std_h
    features["mean_turn_angle"] = float(np.nanmean(turn_angles)) if len(turn_angles) > 0 else np.nan
    features["total_distance"] = float(total_distance)
    features["net_displacement"] = float(net_displacement)
    features["displacement_ratio"] = float(net_displacement/total_distance) if total_distance > 0 else 0.0

    for c in FEATURE_COLS:
        if c not in features:
            features[c] = np.nan
    return features

# --------- FastAPI app ----------
app = FastAPI(title="Ship anomaly API (local)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # dev: open to all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model if available
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print(f"[api] Loaded model from {MODEL_PATH}")
    except Exception as e:
        print(f"[api] Could not load model: {e}")
        model = None
else:
    print(f"[api] Model file not found at {MODEL_PATH}; endpoints requiring model will return 500 until present.")

# --------- request models ----------
class ShipRequest(BaseModel):
    ship_id: Optional[str] = None
    time_window: Optional[int] = None   # minutes
    raw_csv: Optional[str] = None       # optional CSV string to compute features from

# Prediction endpoint
@app.post("/api/check_ship")
def check_ship(req: ShipRequest):
    # compute features either from raw_csv or from ais parquet filtered by ship_id
    if req.raw_csv:
        try:
            from io import StringIO
            df_raw = pd.read_csv(StringIO(req.raw_csv))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")
        features = compute_features_for_ship(df_raw)
    else:
        if not req.ship_id:
            raise HTTPException(status_code=400, detail="Either ship_id or raw_csv must be provided.")
        if not os.path.exists(AIS_PARQUET):
            raise HTTPException(status_code=500, detail=f"AIS parquet not found at {AIS_PARQUET}.")
        df_all = pd.read_parquet(AIS_PARQUET)
        # find mmsi column
        cols_lower = {c.lower(): c for c in df_all.columns}
        mcol = None
        for cand in ("mmsi","ship_id","mmsi_id"):
            if cand in cols_lower:
                mcol = cols_lower[cand]; break
        if mcol is None:
            raise HTTPException(status_code=500, detail="Could not find ship id column in AIS parquet")
        # filter rows (numeric or string)
        try:
            sval = int(str(req.ship_id))
            ship_df = df_all[df_all[mcol] == sval].copy()
        except Exception:
            ship_df = df_all[df_all[mcol].astype(str) == str(req.ship_id)].copy()

        if ship_df.empty:
            raise HTTPException(status_code=404, detail=f"No AIS rows found for ship_id {req.ship_id}")

        # timestamp normalize
        if "timestamp" not in ship_df.columns and "base_date_time" in ship_df.columns:
            ship_df["timestamp"] = pd.to_datetime(ship_df["base_date_time"], errors="coerce")
        elif "timestamp" in ship_df.columns:
            ship_df["timestamp"] = pd.to_datetime(ship_df["timestamp"], errors="coerce")

        # filter by recent time window if requested
        if req.time_window and "timestamp" in ship_df.columns and ship_df["timestamp"].notna().any():
            latest_time = ship_df["timestamp"].max()
            cutoff = latest_time - pd.Timedelta(minutes=int(req.time_window))
            ship_df = ship_df[ship_df["timestamp"] >= cutoff]

        features = compute_features_for_ship(ship_df)

    X = pd.DataFrame([features])[FEATURE_COLS]
    # try lazy model load if not loaded
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            try:
                model = joblib.load(MODEL_PATH)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")
        else:
            raise HTTPException(status_code=500, detail=f"Model not found at {MODEL_PATH}.")

    X_filled = X.fillna(0)

    try:
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(X_filled)[0, 1])
        elif hasattr(model, "decision_function"):
            score = model.decision_function(X_filled)[0]
            proba = 1.0 / (1.0 + math.exp(-score))
        else:
            pred_val = int(model.predict(X_filled)[0])
            proba = float(pred_val)
        pred = int(model.predict(X_filled)[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

    status = "anomaly" if pred == 1 else "normal"
    is_moving = not ( (features.get("total_distance",0) < 10) and (features.get("mean_speed",0) < 0.5) )

    return {
        "ship_id": req.ship_id,
        "is_moving": bool(is_moving),
        "status": status,
        "anomaly_probability": float(proba),
        "features": {k: (None if pd.isna(v) else float(v)) for k,v in features.items()}
    }

# -------------------- ship path endpoints --------------------
class ShipPathRequest(BaseModel):
    ship_id: str
    time_window: Optional[int] = None

# GET version (easy to call from frontend)
@app.get("/api/ship_path")
def ship_path_get(ship_id: str = Query(...), time_window: Optional[int] = Query(None)):
    parquet_path = os.path.join(os.getcwd(), AIS_PARQUET)
    if not os.path.exists(parquet_path):
        raise HTTPException(status_code=500, detail="AIS dataset file not found on server.")
    try:
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading dataset: {e}")

    # detect colnames
    mcol = next((c for c in df.columns if c.lower() in ("mmsi","ship_id")), None)
    if mcol is None:
        raise HTTPException(status_code=500, detail="MMSI column not found in dataset.")

    ts_col = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None)
    lat_col = next((c for c in df.columns if c.lower() in ("lat","latitude")), None)
    lon_col = next((c for c in df.columns if c.lower() in ("lon","lng","longitude")), None)

    sub = df[df[mcol].astype(str) == str(ship_id)].copy()
    if sub.empty:
        return {"points": []}

    if ts_col:
        sub[ts_col] = pd.to_datetime(sub[ts_col], errors="coerce")
        if time_window:
            cutoff = pd.Timestamp.now() - pd.Timedelta(minutes=int(time_window))
            sub = sub[sub[ts_col] >= cutoff]
        sub = sub.sort_values(ts_col)
    else:
        sub = sub.reset_index(drop=True)

    if lat_col and lon_col:
        pts = []
        for _, r in sub[[lat_col, lon_col] + ([ts_col] if ts_col else [])].iterrows():
            lat = r.get(lat_col); lon = r.get(lon_col)
            if pd.isna(lat) or pd.isna(lon):
                continue
            ts = r.get(ts_col) if ts_col else None
            pts.append({"lat": float(lat), "lon": float(lon), "timestamp": (str(ts) if ts is not None else None)})
        # optional downsample
        MAX = 2000
        if len(pts) > MAX:
            step = max(1, int(len(pts)/MAX))
            pts = pts[::step]
        return {"ship_id": ship_id, "points": pts}
    else:
        return {"ship_id": ship_id, "points": []}
