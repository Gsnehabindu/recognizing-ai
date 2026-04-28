# 🏃 Human Activity Recognition (HAR) System

A full-stack **sensor-based Human Activity Recognition** system with a hybrid **Random Forest + CNN-BiLSTM** ensemble, a modern React dashboard, and simulated Vision AI features.

![Tech Stack](https://img.shields.io/badge/React-18-blue?logo=react)
![TypeScript](https://img.shields.io/badge/TypeScript-5.5-blue?logo=typescript)
![Python](https://img.shields.io/badge/Python-3.10-green?logo=python)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey?logo=flask)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange?logo=tensorflow)

---

## 📁 Project Structure

```
har_project/
├── python_ml/                    # Backend ML API
│   ├── app.py                    # Flask REST API
│   ├── train.py                  # Model training pipeline
│   ├── data_preprocessing.py     # Data cleaning & splitting
│   ├── feature_engineering.py    # HAR feature extraction
│   ├── model.py                  # Model definitions (RF + BiLSTM)
│   ├── evaluation.py             # Evaluation & metrics
│   ├── inference.py              # Inference utilities
│   ├── generate_sample_data.py   # Sample data generator
│   ├── generate_extended_data.py # Extended dataset generator
│   ├── requirements.txt          # Python dependencies
│   ├── data/                     # Raw sensor CSVs (not in git)
│   ├── models/                   # Trained models (not in git)
│   └── outputs/                  # Training plots (not in git)
│
└── website/                      # Frontend React App
    ├── src/
    │   ├── App.tsx               # Main app with routing
    │   ├── main.tsx              # Entry point
    │   └── index.css             # Tailwind styles
    ├── index.html
    ├── package.json
    ├── vite.config.ts
    ├── tailwind.config.js
    └── tsconfig.json
```

---

## ✨ Features

### 🤖 Activity Recognition (Sensor-Based)
- **16+ Activities**: Walking, Jogging, Stairs, Sitting, Standing, Kicking, Eating, Drinking, Playing, Sleeping, Typing, and more
- **Hybrid Ensemble**: Random Forest (40%) + CNN-BiLSTM (60%) for optimal accuracy (~92%)
- **Live Simulation**: Generate synthetic sensor windows and classify in real-time
- **CSV Upload**: Batch-process sensor CSV files

### 👁️ Vision AI (Simulated)
- 😷 **Mask Detection**
- 😊 **Emotion Recognition** (7 emotions)
- 👥 **Person Counter**
- 🧍 **Pose Estimation** with skeleton overlay

### 📊 Dashboard & Explainability
- Live confidence sparklines & activity heatmaps
- Real-time sensor waveform visualization
- Feature importance analysis
- Model comparison & tech-stack explanations

---

## 🚀 Quick Start

### 1. Backend (Python + Flask)

```bash
cd python_ml

# Create virtual environment
python -m venv har_env
har_env\Scripts\activate        # Windows
source har_env/bin/activate     # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Train models (optional — generates .h5/.pkl files)
python train.py

# Start the API server
python app.py
```

The API will be available at **`http://localhost:5000`**.

### 2. Frontend (React + Vite)

```bash
cd website

# Install dependencies
npm install

# Start development server
npm run dev
```

The website will be available at **`http://localhost:5173`**.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | API status, model accuracy, class list |
| GET | `/activities` | List of supported activities |
| POST | `/predict` | Send sensor JSON → get prediction |
| POST | `/predict/upload` | Upload CSV → batch predictions |
| GET | `/simulate?activity=...` | Simulate a sensor window |
| GET | `/history?n=50` | Recent prediction log |

---

## 🧠 Model Architecture

| Component | Description | Accuracy |
|-----------|-------------|----------|
| **Random Forest** | 300 trees on statistical features | ~87% |
| **CNN-BiLSTM** | 1D conv + bidirectional LSTM on raw sequences | ~89% |
| **Ensemble** | Weighted average (0.4 RF + 0.6 LSTM) | ~92% |

---

## 🛠️ Tech Stack

### Backend
- **Python 3.10+**
- **Flask** + Flask-CORS
- **TensorFlow / Keras** (CNN-BiLSTM)
- **scikit-learn** (Random Forest)
- **pandas / numpy** (data processing)
- **matplotlib / seaborn** (visualization)

### Frontend
- **React 18** + TypeScript
- **Vite** (build tool)
- **Tailwind CSS** (styling)
- **Lucide React** (icons)
- **HTML5 Canvas API** (live waveforms & pose drawing)

---

## 📊 Dataset

Trained on the **WISDM-51** smartphone accelerometer dataset with 6-axis sensor readings (accelerometer + gyroscope). Extended with synthetic samples to cover 16 diverse daily activities.

---

## 📜 License

MIT License — feel free to use, modify, and distribute.

---

Built with 💙 for sensor-based AI research.

