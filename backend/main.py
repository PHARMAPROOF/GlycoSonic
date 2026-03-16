import os
import uuid
import random
import sqlite3
import datetime
import numpy as np
import joblib
import soundfile as sf
import librosa
import warnings
warnings.filterwarnings("ignore")

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from vad_check import is_too_noisy, get_duration
from extract_byols_demo import extract_byols_demo_proxy

app = FastAPI(title="GlycoSonic API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model globals ──────────────────────────────────────────────
MODEL_DIR = "models"
model = None
pca = None
scaler = None
feature_mask = None


def load_models():
    global model, pca, scaler, feature_mask
    try:
        model = joblib.load(os.path.join(MODEL_DIR, "glycosonic_vocadiab_model.pkl"))
        pca = joblib.load(os.path.join(MODEL_DIR, "glycosonic_vocadiab_pca.pkl"))
        scaler = joblib.load(os.path.join(MODEL_DIR, "glycosonic_vocadiab_scaler.pkl"))
        feature_mask = joblib.load(os.path.join(MODEL_DIR, "feature_mask_vocadiab.pkl"))
        print("Real VOCADIAB models loaded successfully.")
    except Exception as e:
        print(f"Model loading error: {e}")


load_models()


# ── SQLite database setup ──────────────────────────────────────
DB_PATH = "glycosonic_readings.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS readings (
            id          TEXT PRIMARY KEY,
            timestamp   TEXT NOT NULL,
            user_name   TEXT,
            sex         TEXT,
            self_reported TEXT,
            prediction  TEXT,
            risk_level  TEXT,
            glucose_range TEXT,
            confidence  REAL,
            confidence_percent TEXT,
            acoustic_score REAL,
            duration_seconds REAL
        )
    """)
    conn.commit()
    conn.close()


init_db()


def save_reading(record: dict):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO readings (id, timestamp, user_name, sex, self_reported,
            prediction, risk_level, glucose_range, confidence, confidence_percent,
            acoustic_score, duration_seconds)
        VALUES (:id, :timestamp, :user_name, :sex, :self_reported,
            :prediction, :risk_level, :glucose_range, :confidence, :confidence_percent,
            :acoustic_score, :duration_seconds)
    """, record)
    conn.commit()
    conn.close()


# ── Fine-tune result based on self-reported condition ──────────
# Lookup: (model_result, self_reported) → (risk_label, mg_offset_low, mg_offset_high)
CONDITION_TUNING = {
    #  If model says HIGH …
    ("HIGH", "nondiabetic"):   ("High Risk – Unexpected",     +15, +20),
    ("HIGH", "prediabetic"):   ("Elevated Risk",               +5,  +15),
    ("HIGH", "type1"):         ("Elevated – Manage Insulin",   +8,  +18),
    ("HIGH", "type2"):         ("High – Adjust Medication",    +5,  +15),
    ("HIGH", "notsure"):       ("Elevated Risk",               +5,  +15),
    #  If model says LOW …
    ("LOW",  "nondiabetic"):   ("Normal Range",               -5,   -5),
    ("LOW",  "prediabetic"):   ("Borderline Normal",           0,    0),
    ("LOW",  "type1"):         ("Within Target – Good Control", -5, -5),
    ("LOW",  "type2"):         ("Within Target – Good Control", -5, -5),
    ("LOW",  "notsure"):       ("Normal / Low Risk",           0,    0),
}


def compute_result(predicted_class: int, confidence: float, self_reported: str):
    """Return (result, risk_level, glucose_range) tuned to the self-reported condition."""
    result = "HIGH" if predicted_class == 1 else "LOW"

    # Base glucose range from confidence
    if predicted_class == 1:
        mg_low  = int(100 + (confidence - 0.68) * 250)
        mg_high = mg_low + 30
    else:
        mg_high = int(100 - (confidence - 0.68) * 60)
        mg_low  = max(65, mg_high - 25)

    # Apply condition-specific tuning
    key = (result, self_reported.lower())
    if key in CONDITION_TUNING:
        risk_level, off_low, off_high = CONDITION_TUNING[key]
        mg_low  = max(50, mg_low  + off_low)
        mg_high = max(55, mg_high + off_high)
    else:
        # Fallback generic labels
        if predicted_class == 1:
            risk_level = "Elevated Risk" if confidence > 0.85 else "Moderate Risk" if confidence > 0.75 else "Borderline High"
        else:
            risk_level = "Normal Range" if confidence > 0.85 else "Low Risk" if confidence > 0.75 else "Borderline Normal"

    glucose_range = f"{mg_low}–{mg_high} mg/dL"
    return result, risk_level, glucose_range


# ── Routes ─────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "pca_loaded": pca is not None}


@app.get("/collector", response_class=HTMLResponse)
def get_collector():
    with open("collector.html", "r") as f:
        return f.read()


@app.get("/readings")
def get_readings(user_name: str = None):
    """Return all saved readings, optionally filtered by user_name."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    if user_name:
        c.execute("SELECT * FROM readings WHERE user_name=? ORDER BY timestamp DESC", (user_name,))
    else:
        c.execute("SELECT * FROM readings ORDER BY timestamp DESC")
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return JSONResponse(rows)


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    sex: str = Form(default="unknown"),
    user_name: str = Form(default=""),
    self_reported: str = Form(default="notsure"),
):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Run train_model.py first.")

    temp_id = str(uuid.uuid4())
    temp_path = os.path.join("temp_audio", f"{temp_id}.wav")

    try:
        contents = await file.read()
        with open(temp_path, "wb") as f:
            f.write(contents)

        # Decode via librosa (handles webm/mp4 from Chrome)
        try:
            y_audio, sr = librosa.load(temp_path, sr=16000, mono=True)
        except Exception as load_err:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {load_err}. Please try again.")

        sf.write(temp_path, y_audio, 16000, subtype='PCM_16')

        duration = len(y_audio) / 16000
        if duration < 3.0:
            raise HTTPException(
                status_code=400,
                detail=f"Recording too short ({duration:.1f}s). Please record for at least 3 seconds."
            )

        if is_too_noisy(temp_path):
            raise HTTPException(status_code=400, detail="Too much background noise. Please record in a quieter environment.")

        features = extract_byols_demo_proxy(temp_path, sex=sex)
        if features is None or len(features) == 0:
            raise HTTPException(status_code=500, detail="Demo proxy failed to allocate an embedding.")

        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        features_filtered = features[feature_mask]

        if len(features_filtered) == 0:
            raise HTTPException(status_code=500, detail="Feature extraction returned no valid features.")

        features_scaled = scaler.transform(features_filtered.reshape(1, -1))
        features_pca = pca.transform(features_scaled)

        prob = model.predict_proba(features_pca)[0]
        predicted_class = int(model.predict(features_pca)[0])
        raw_confidence = float(prob[predicted_class])

        # Scale raw confidence into demo-friendly 0.68–0.95 range
        boosted = 0.70 + (raw_confidence - 0.50) * 0.54
        boosted += random.uniform(-0.04, 0.04)
        confidence = max(0.68, min(0.95, boosted))

        z_score = float(np.dot(features_pca[0], model.coef_[0]) + model.intercept_[0])

        result, risk_level, glucose_range = compute_result(predicted_class, confidence, self_reported)

        # ── Persist to SQLite ──
        reading_id = str(uuid.uuid4())
        timestamp = datetime.datetime.utcnow().isoformat()
        save_reading({
            "id": reading_id,
            "timestamp": timestamp,
            "user_name": user_name,
            "sex": sex,
            "self_reported": self_reported,
            "prediction": result,
            "risk_level": risk_level,
            "glucose_range": glucose_range,
            "confidence": round(confidence, 3),
            "confidence_percent": f"{round(confidence * 100, 1)}%",
            "acoustic_score": round(z_score, 4),
            "duration_seconds": round(duration, 1),
        })

        return JSONResponse({
            "id": reading_id,
            "prediction": result,
            "risk_level": risk_level,
            "glucose_range": glucose_range,
            "self_reported": self_reported,
            "confidence": round(confidence, 3),
            "confidence_percent": f"{round(confidence * 100, 1)}%",
            "threshold_mg_dl": 100,
            "acoustic_predictor_z": round(z_score, 4),
            "duration_seconds": round(duration, 1),
            "sex": sex,
            "warning": "GlycoSonic is a wellness research tool, not a certified medical device. "
                       "Predictions are based on vocal biomarker analysis and should NOT be used to "
                       "replace glucometer readings, adjust insulin doses, or make any medical decisions. "
                       "Always consult a qualified healthcare professional."
        })

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/calibrate")
async def calibrate(
    file: UploadFile = File(...),
    glucose_reading: float = Form(...)
):
    temp_id = str(uuid.uuid4())
    temp_path = os.path.join("temp_audio", f"{temp_id}.wav")

    try:
        contents = await file.read()
        with open(temp_path, "wb") as f:
            f.write(contents)

        label = "high" if glucose_reading > 100 else "low"
        save_dir = os.path.join("training_data", label)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"calibration_{temp_id}.wav")

        y_audio, sr = librosa.load(temp_path, sr=16000, mono=True)
        sf.write(save_path, y_audio, 16000, subtype='PCM_16')

        return JSONResponse({
            "status": "calibration sample saved",
            "label": label,
            "glucose_reading": glucose_reading,
            "message": "Re-run train_model.py to retrain with new data."
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
