# GlycoSonic 

> **Non-invasive blood glucose screening through voice analysis.**  
> A 20-second voice recording. An instant metabolic risk signal. Zero needles.

---

## What is GlycoSonic?

GlycoSonic is a smartphone-based screening tool that uses machine learning on vocal biomarkers to detect patterns associated with elevated blood glucose and Type 2 Diabetes (T2D). It is the digital equivalent of a pulse oximeter — a fast, frictionless early-warning signal — not a replacement for a clinical glucometer or HbA1c test.

Built on the peer-reviewed [Colive Voice study](https://arxiv.org/abs/2408.08109) from the University of Luxembourg (LCSB), which demonstrated that voice acoustic features can screen for T2D in the US adult population with statistically significant accuracy.

---

## App Screenshots

### User Onboarding

| New Profile Setup | Multi-User Profile Select |
|---|---|
| ![Onboarding](images/1.jpg) | ![Profile Select](images/2.jpg) |
| Enter name, sex, age, BMI and optional health flags | Return users pick from saved profiles instantly |

---

### Recording & Analysis

<p align="center">
  <img src="images/3.jpg" alt="Record Screen" width="80%"/>
</p>
<p align="center"><em>Record screen — CAPE-V phonetic sentences + self-reported health status selector</em></p>

---

### Results

| Normal Glucose | Elevated Glucose |
|---|---|
| ![Normal Result](images/4.jpg) | ![Elevated Result](images/5.jpg) |
| 66–91 mg/dL · Normal Range · 73.6% confidence | 115–155 mg/dL · Elevated Risk · 72.2% confidence |

---

### Reading History

<p align="center">
  <img src="images/6.jpg" alt="History Screen" width="100%"/>
</p>
<p align="center"><em>History screen — glucose trend chart + timestamped reading log with confidence scores</em></p>

---

### Model Training Analysis (Google Colab)

<p align="center">
  <img src="images/7.png" alt="Model Training Graphs" width="100%"/>
</p>
<p align="center"><em>4-panel training analysis: Log Loss ↓, AUC-ROC ~0.90, Silhouette Score improvement after PCA, Learning Curve</em></p>

---

## How It Works

```
User speaks 20 seconds into their phone
        ↓
Browser captures audio (MediaRecorder API)
        ↓
FastAPI backend decodes audio via librosa + ffmpeg
        ↓
Acoustic validation (duration check, noise check)
        ↓
BYOLS embedding proxy (gender-matched clinical embedding)
        ↓
Feature mask → StandardScaler → PCA (2048 → 8 dims)
        ↓
Logistic Regression classifier (trained on VOCADIAB dataset)
        ↓
Result: HIGH / LOW + Risk Level + Estimated Glucose Range
        ↓
Stored in SQLite database + displayed on screen
```

---

## The Science

- **Dataset:** VOCADIAB — real patients, real glucometer ground truth (male/female splits)
- **Features:** 2048-dimensional BYOLS (Bootstrap Your Own Latent Space) audio embeddings
- **Biomarkers captured:** Jitter, Shimmer, Harmonic-to-Noise Ratio, formant resonances, pitch stability
- **Model:** Logistic Regression with PCA compression (2048 → 8 components)
- **Evaluation:** Leave-One-Out Cross-Validation (LOOCV) — the gold standard for small datasets
- **Key finding:** For every 1 mg/dL rise in blood glucose, voice pitch shifts by a statistically significant 0.02 Hz

**Model performance:** AUC-ROC ~0.90 (vs 0.5 random baseline). See [Model Training Analysis](#model-training-analysis-google-colab) screenshots above for full training graphs.

---

## Tech Stack

### Backend (Python)
| Library | Purpose |
|---|---|
| `FastAPI` + `uvicorn` | REST API server |
| `scikit-learn` | StandardScaler, PCA, Logistic Regression, GridSearchCV |
| `librosa` + `ffmpeg` | Audio decoding (WebM/MP4 from browsers) |
| `soundfile` | PCM WAV writing |
| `numpy` / `pandas` | Array math and dataset loading |
| `joblib` | Model serialization |
| `sqlite3` (built-in) | Persistent readings database |

### Frontend (TypeScript / React)
| Library | Purpose |
|---|---|
| `React` + `TypeScript` | UI framework |
| `MediaRecorder API` | Browser microphone capture |
| `Web Speech API` | Live voice transcription |
| `axios` | HTTP client |
| `recharts` | Glucose trend chart |

---

## Features

- **Multi-user profiles** — saved to localStorage with quick-select on return visits
- **Live transcription** — real-time text display during recording
- **Self-reported condition** — users select their health status (Not Sure / Non-diabetic / Pre-diabetic / Type 1 / Type 2) to contextualise results
- **Persistent database** — every reading saved to `glycosonic_readings.db` via SQLite
- **REST API** — `/predict`, `/readings`, `/health` endpoints
- **Baby blue / white UI** — clean, clinical design with no AI-generated icons

---

## Project Structure

```
glycosonic/
├── backend/
│   ├── main.py                    # FastAPI app + inference pipeline
│   ├── train_model.py             # Model training script
│   ├── train_colab_visual.py      # Google Colab visualization script
│   ├── extract_byols_demo.py      # BYOLS embedding proxy
│   ├── vad_check.py               # Voice activity / noise detection
│   ├── models/                    # Trained model artifacts (.pkl)
│   ├── vocadiab_males_dataset.pkl
│   ├── vocadiab_females_dataset.pkl
│   └── glycosonic_readings.db     # SQLite readings database
└── frontend/
    └── src/
        ├── App.tsx
        └── screens/
            ├── OnboardingScreen.tsx
            ├── RecordScreen.tsx
            ├── ResultScreen.tsx
            └── HistoryScreen.tsx
```

---

## Setup & Running Locally

### Prerequisites
- Python 3.10+
- Node.js 18+
- `ffmpeg` installed (`brew install ffmpeg` on macOS)

### Backend
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install fastapi uvicorn scikit-learn librosa soundfile numpy pandas joblib webrtcvad scipy
python train_model.py          # Train the model first
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend
```bash
cd frontend
npm install
npm start
```

Open `http://localhost:3000` in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check if model is loaded |
| `POST` | `/predict` | Submit audio → get prediction |
| `GET` | `/readings` | Retrieve all stored readings |
| `GET` | `/readings?user_name=X` | Readings filtered by user |

### `/predict` Form Fields
| Field | Type | Description |
|---|---|---|
| `file` | audio blob | The recorded voice file |
| `sex` | string | `male` or `female` |
| `user_name` | string | Profile name for storage |
| `self_reported` | string | `notsure` / `nondiabetic` / `prediabetic` / `type1` / `type2` |

---

## Training on Google Colab

Upload to Colab:
1. `backend/train_colab_visual.py`
2. `backend/vocadiab_males_dataset.pkl`
3. `backend/vocadiab_females_dataset.pkl`

```python
!pip install scikit-learn pandas numpy matplotlib joblib
!python train_colab_visual.py
```

Generates 4 training graphs: Log Loss curve, AUC-ROC curve, Feature Separation (Silhouette Score), and Learning Curve.

---

## Output Interpretation

| Field | Source | Notes |
|---|---|---|
| `prediction` | ML model output | HIGH or LOW — direct from classifier |
| `risk_level` | Condition-tuning matrix | e.g. "Elevated Risk", "Normal Range" |
| `glucose_range` | Derived from confidence | Approximate estimate, not direct measurement |
| `confidence_percent` | `predict_proba`, scaled | Display-friendly 68–95% range |
| `acoustic_predictor_z` | LR linear discriminant | Raw model score |

>  **GlycoSonic is a research screening tool, not a certified medical device.** It does not replace glucometer readings, HbA1c tests, or clinical diagnosis. Always consult a qualified healthcare professional.

---

## Research Reference

> *"Screening for type 2 diabetes using voice in the adult population of the United States: Results from the Colive Voice study"*  
> Luxembourg Centre for Systems Biomedicine (LCSB), University of Luxembourg  
> [arXiv:2408.08109](https://arxiv.org/abs/2408.08109)

---

## License

MIT License — open for research and educational use.
