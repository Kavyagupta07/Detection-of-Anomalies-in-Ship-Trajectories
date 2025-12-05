🚢 ShipGuard — Real-Time AIS Trajectory Monitoring & Anomaly Detection
AI-powered ship movement intelligence with live trajectory visualization

ShipGuard is an end-to-end ML system designed to detect anomalous ship behavior using AIS (Automatic Identification System) trajectory data.
The platform integrates:

✔️ Machine-learning anomaly detection

✔️ Real-time FastAPI backend

✔️ Interactive monitoring dashboard

✔️ Live map with historical movement visualization

✔️ Ship-specific trajectory analytics

This project can be used for maritime security, vessel tracking, and suspicious-movement monitoring.

🔥 Features
🛰️ 1. AIS Data Processing

Cleaning & imputing missing AIS readings

Sliding-window temporal feature extraction

Speed, heading, turn angle, displacement metrics

Outlier removal + robust preprocessing pipeline

🤖 2. ML-based Anomaly Detection

Your model uses:

Isolation Forest for unsupervised anomaly detection

One-Class SVM (support vector machine approach)

Combined using a scikit-learn Pipeline

Tuned using GridSearch + cross-validation

Probabilistic output for anomaly level

⚙️ 3. Backend API (FastAPI)

Endpoints include:

Endpoint	Description
POST /api/check_ship	Returns anomaly score, movement status, model metrics
GET /api/ship_path	Returns lat/lon trail for map visualization
GET /	Health check

Integrated CORS for UI → API communication.

🖥️ 4. Interactive Frontend UI

Built using HTML, CSS, JS:

Login screen (demo mode)

Ship status dashboard

Real-time prediction display

Confidence + anomaly levels

Ship movement indicators

🗺️ 5. Live Map Visualization

Leaflet.js map

Dynamic ship emoji marker

Auto-centering on ship

Polyline showing last N minutes of trajectory

📊 6. Tools & Utilities

Script for extracting moving MMSIs only

Notebook for EDA + model development

Visualization of ship speed, displacement, and heading

🧠 Machine Learning Workflow Overview
1. AIS Data Loading

Sources: .parquet logs containing MMSI, latitude, longitude, timestamp, SOG, heading.

2. Feature Engineering

Extracted from sliding windows:

Mean / max / std speed

Heading stability

Turn angle variation

Total distance

Net displacement

Displacement ratio

Speed change per minute

3. Model Training

Algorithms used:

✔ Isolation Forest (unsupervised anomaly detection)

✔ One-Class SVM (hyperplane-based detector)

✔ Pipeline (Imputer → Scaler → Model)

✔ Grid Search tuning

4. Prediction Pipeline

Given a ship MMSI:

Extract last N minutes of AIS points

Compute features

Run through trained pipeline

Return:

is_moving

status (normal / anomalous)

anomaly_probability

Raw features

📂 Project Structure
ShipGuard/
│
├── api.py                   # FastAPI backend
├── best_model_tuned.joblib # ML model
├── ais_subset.parquet      # AIS sample dataset
│
├── index.html              # Main web dashboard UI
├── ship_map.html           # Map visualization page
│
├── list_moving.py          # Extract moving MMSIs
├── load.ipynb              # Feature engineering + model training notebook
│
├── moving_mmsi.csv         # MMSIs with movement
├── moving_highspeed.csv    # Ships with high max-speed
│
└── README.md

🚀 How to Run the Project
1. Create & activate environment
python -m venv venv
venv\Scripts\activate    # Windows

2. Install requirements
pip install fastapi uvicorn pandas numpy scikit-learn joblib python-multipart

3. Start backend server
python -m uvicorn api:app --reload --host 0.0.0.0 --port 8000

4. Open the frontend

Use VS Code’s Live Server or open:

index.html

🗺️ Map Page

For ship path visualization, open:

ship_map.html


It automatically loads the last selected MMSI from localStorage.

📈 Example Prediction Output
{
  "ship_id": "368368960",
  "is_moving": false,
  "status": "normal",
  "anomaly_probability": 0.011,
  "features": {
    "mean_speed": 0.0,
    "mean_heading": 126.0,
    "total_distance": 0.0
  }
}

🎯 Use Cases

Maritime security

Suspicious ship movement monitoring

Coastal surveillance

Fleet tracking

Anomaly detection in large AIS datasets

🛠️ Technologies Used
Component	Technology
ML	scikit-learn (Isolation Forest + One-Class SVM)
Backend	FastAPI, Uvicorn
Frontend	HTML / CSS / JavaScript
Map	Leaflet.js
Data	AIS logs (NOAA AIS)
Storage	joblib model serialization
📌 Future Improvements

Real-time streaming via WebSockets

LSTM-based trajectory forecasting

Heatmaps for anomaly clusters

Support for global AIS datasets (Terrestrial + Satellite)

🙋‍♂️ Author

Kavya Gupta
AI/ML Engineer |
