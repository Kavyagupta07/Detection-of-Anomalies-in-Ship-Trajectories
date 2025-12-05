# list_moving_highspeed.py
import pandas as pd
import numpy as np
import math

PARQUET = "ais_subset.parquet"   # change if your file name differs
OUT_CSV = "moving_highspeed.csv"
MIN_SPEED_KNOTS = 10.0           # threshold you asked for

print("Reading", PARQUET)
df = pd.read_parquet(PARQUET)

print("Columns available:", df.columns.tolist()[:60])

# detect usual column names (safe fallback)
mmsi_col = next((c for c in df.columns if c.lower() == "mmsi"), None)
time_col = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None)
lat_col = next((c for c in df.columns if c.lower() in ("lat","latitude")), None)
lon_col = next((c for c in df.columns if c.lower() in ("lon","lng","longitude")), None)
speed_col = next((c for c in df.columns if c.lower() in ("sog","speed","speed_knots","speed_over_ground")), None)

print("Using columns:", mmsi_col, lat_col, lon_col, time_col, speed_col)

if mmsi_col is None:
    raise SystemExit("No MMSI column found. Aborting.")

# rename to canonical names
rename_map = {}
if mmsi_col: rename_map[mmsi_col] = "mmsi"
if lat_col: rename_map[lat_col] = "lat"
if lon_col: rename_map[lon_col] = "lon"
if time_col: rename_map[time_col] = "timestamp"
if speed_col: rename_map[speed_col] = "speed"
df = df.rename(columns=rename_map)

# convert types
if "speed" in df.columns:
    df["speed"] = pd.to_numeric(df["speed"], errors="coerce")
if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
if "lat" in df.columns and "lon" in df.columns:
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")

# Haversine vectorized helper (meters)
def haversine_np(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1 = np.deg2rad(lat1); phi2 = np.deg2rad(lat2)
    dphi = np.deg2rad(lat2 - lat1); dl = np.deg2rad(lon2 - lon1)
    a = np.sin(dphi/2.0)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dl/2.0)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

results = []
grouped = df.groupby("mmsi", sort=False)
print("Total unique MMSIs in file:", len(grouped))

for mmsi, g in grouped:
    row = {"mmsi": mmsi, "n": len(g)}
    # speeds
    if "speed" in g.columns:
        row["max_speed"] = float(g["speed"].max(skipna=True)) if g["speed"].notna().any() else np.nan
        row["mean_speed"] = float(g["speed"].mean(skipna=True)) if g["speed"].notna().any() else np.nan
    else:
        row["max_speed"] = np.nan
        row["mean_speed"] = np.nan

    # distance if lat/lon available
    total_dist = np.nan
    if "lat" in g.columns and "lon" in g.columns and len(g) >= 2:
        if "timestamp" in g.columns and g["timestamp"].notna().any():
            g = g.sort_values("timestamp")
        lats = g["lat"].to_numpy(dtype=float)
        lons = g["lon"].to_numpy(dtype=float)
        # compute pairwise successive distances
        if len(lats) >= 2:
            dists = haversine_np(lats[:-1], lons[:-1], lats[1:], lons[1:])
            total_dist = float(np.nansum(dists))
    row["total_distance_m"] = total_dist

    results.append(row)

res_df = pd.DataFrame(results)

# Filter: max_speed > MIN_SPEED_KNOTS OR total_distance big (this line uses knots threshold)
mask_speed = res_df["max_speed"].fillna(0) > MIN_SPEED_KNOTS
filtered = res_df[mask_speed].copy()
print("Ships with max_speed >", MIN_SPEED_KNOTS, "knots:", len(filtered))

# Sort by total distance descending (NaN -> treated as -inf so last)
filtered = filtered.sort_values("total_distance_m", ascending=False)

# Save and show top 50
filtered.to_csv(OUT_CSV, index=False)
print("Saved", OUT_CSV)
print("Top 10 (by total_distance_m):")
print(filtered.head(10).to_string(index=False))
