"""
Flask API — Sensor-Based HAR System
Loads RF + CNN-BiLSTM models trained on real WISDM-51 accelerometer data.
Run: python app.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np, pandas as pd
import joblib, os, time, json
from collections import deque
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

BASE       = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE, 'models')
RF_PATH    = os.path.join(MODEL_DIR, 'random_forest_model.pkl')
LSTM_PATH  = os.path.join(MODEL_DIR, 'lstm_model.h5')
SCALER_PATH= os.path.join(MODEL_DIR, 'scaler.pkl')
LE_PATH    = os.path.join(MODEL_DIR, 'label_encoder.pkl')
META_PATH  = os.path.join(MODEL_DIR, 'model_meta.json')

rf_model      = None
lstm_model    = None
scaler        = None
label_encoder = None
models_loaded = False
label_classes = []
rf_weight     = 0.4
lstm_weight   = 0.6
n_features    = 6
pred_history  = deque(maxlen=200)
model_accuracy= {}

ALL_ACTIVITIES = [
    'Jogging','Walking','Stairs','Sitting','Standing',
    'Kicking','catch','dribbling','shooting','clapping','jumping',
    'Eating','Drinking','Playing','Sleeping','Typing'
]

SIM_PROFILES = {
    'walking':   {'std':1.5, 'freq':1.5, 'z':9.5},
    'jogging':   {'std':3.0, 'freq':2.5, 'z':9.8},
    'stairs':    {'std':2.0, 'freq':1.0, 'z':9.6},
    'sitting':   {'std':0.1, 'freq':0.1, 'z':9.8},
    'standing':  {'std':0.2, 'freq':0.1, 'z':9.8},
    'kicking':   {'std':3.5, 'freq':0.8, 'z':9.7},
    'jumping':   {'std':2.5, 'freq':1.0, 'z':10.5},
    'eating':    {'std':0.4, 'freq':0.5, 'z':9.8},
    'drinking':  {'std':0.5, 'freq':0.6, 'z':9.5},
    'playing':   {'std':3.5, 'freq':2.0, 'z':10.0},
    'sleeping':  {'std':0.05,'freq':0.05,'z':9.8},
    'typing':    {'std':0.3, 'freq':1.5, 'z':9.8},
    'clapping':  {'std':1.0, 'freq':3.0, 'z':9.8},
    'dribbling': {'std':2.0, 'freq':2.0, 'z':9.6},
    'shooting':  {'std':2.5, 'freq':0.6, 'z':9.7},
    'catch':     {'std':1.0, 'freq':0.5, 'z':9.5},
}


def load_models():
    global rf_model, lstm_model, scaler, label_encoder
    global models_loaded, label_classes, rf_weight, lstm_weight
    global n_features, model_accuracy

    try:
        from tensorflow import keras

        # Load metadata first
        if os.path.exists(META_PATH):
            with open(META_PATH) as f:
                meta = json.load(f)

            # CRITICAL CHECK — reject image models
            if meta.get('is_image_model', False):
                print("⚠️  Model is an IMAGE model — not compatible with sensor API.")
                print("   Delete models/ folder and run: python train.py")
                label_classes = ALL_ACTIVITIES
                return

            label_classes  = meta.get('classes', ALL_ACTIVITIES)
            rf_weight      = meta.get('rf_weight', 0.4)
            lstm_weight    = meta.get('lstm_weight', 0.6)
            n_features     = meta.get('n_features', 6)
            model_accuracy = {
                'rf':       meta.get('rf_accuracy', 0),
                'lstm':     meta.get('lstm_accuracy', 0),
                'ensemble': meta.get('ens_accuracy', 0),
            }
            print(f"📊 RF:{model_accuracy['rf']:.2%}  "
                  f"LSTM:{model_accuracy['lstm']:.2%}  "
                  f"Ensemble:{model_accuracy['ensemble']:.2%}")

        if not (os.path.exists(RF_PATH) and os.path.exists(LSTM_PATH)):
            label_classes = ALL_ACTIVITIES
            print("⚠️  No models found — DEMO mode")
            print("   Run: python train.py")
            return

        rf_model   = joblib.load(RF_PATH)
        lstm_input = keras.models.load_model(LSTM_PATH)

        # CRITICAL: check that loaded LSTM expects sensor data (not images)
        input_shape = lstm_input.input_shape
        print(f"   LSTM input shape: {input_shape}")
        if len(input_shape) == 4:  # (batch, height, width, channels) = image model
            print("❌ Loaded model is an IMAGE model! Cannot use for sensor data.")
            print("   Delete models/ folder contents and run: python train.py")
            label_classes = ALL_ACTIVITIES
            return

        lstm_model = lstm_input

        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
            print("✅ Scaler loaded")
        if os.path.exists(LE_PATH):
            label_encoder = joblib.load(LE_PATH)
            label_classes = list(label_encoder.classes_)
            print(f"✅ Classes: {label_classes}")
        elif hasattr(rf_model, 'classes_'):
            label_classes = list(rf_model.classes_)

        models_loaded = True
        n_features    = lstm_model.input_shape[-1]
        print(f"✅ Models loaded! {len(label_classes)} classes, {n_features} features")

    except Exception as e:
        label_classes = ALL_ACTIVITIES
        print(f"⚠️  Load error: {e}")
        import traceback; traceback.print_exc()


load_models()


def demo_predict(labels):
    w   = np.random.dirichlet(np.ones(len(labels))*0.5)
    idx = int(np.argmax(w))
    return {
        'activity':          labels[idx],
        'confidence':        round(float(w[idx])*100,2),
        'rf_activity':       labels[idx],
        'rf_confidence':     round(float(w[idx])*100,2),
        'lstm_activity':     labels[idx],
        'lstm_confidence':   round(float(w[idx])*100,2),
        'all_probabilities': {l:round(float(p)*100,2) for l,p in zip(labels,w)},
        'demo': True,
    }


def real_predict(window: np.ndarray) -> dict:
    from feature_engineering import HARFeatureExtractor

    # Scale
    ws = scaler.transform(window) if scaler else window

    # Pad/trim features to match model
    if ws.shape[1] != n_features:
        if ws.shape[1] < n_features:
            pad = np.zeros((ws.shape[0], n_features-ws.shape[1]), dtype=np.float32)
            ws  = np.hstack([ws, pad])
        ws = ws[:, :n_features]

    # RF
    fe   = HARFeatureExtractor(window_size=50)
    fa   = np.nan_to_num(
        np.array(list(fe.extract_all_features(ws).values())).reshape(1,-1),
        nan=0.0, posinf=0.0, neginf=0.0)
    rf_p   = rf_model.predict_proba(fa)[0]
    rf_idx = int(np.argmax(rf_p))

    # LSTM
    lstm_p   = lstm_model.predict(ws.reshape(1,50,n_features), verbose=0)[0]
    lstm_idx = int(np.argmax(lstm_p))

    # Ensemble
    n     = min(len(rf_p), len(lstm_p))
    ens   = rf_weight*rf_p[:n] + lstm_weight*lstm_p[:n]
    e_idx = int(np.argmax(ens))

    if label_encoder:
        all_lbls = list(label_encoder.classes_)
        rf_lbl   = label_encoder.inverse_transform([rf_idx])[0]   if rf_idx  <len(all_lbls) else '?'
        lstm_lbl = label_encoder.inverse_transform([lstm_idx])[0] if lstm_idx<len(all_lbls) else '?'
        ens_lbl  = label_encoder.inverse_transform([e_idx])[0]    if e_idx   <len(all_lbls) else '?'
    else:
        all_lbls = label_classes
        rf_lbl   = all_lbls[rf_idx]   if rf_idx  <len(all_lbls) else '?'
        lstm_lbl = all_lbls[lstm_idx] if lstm_idx<len(all_lbls) else '?'
        ens_lbl  = all_lbls[e_idx]    if e_idx   <len(all_lbls) else '?'

    return {
        'activity':          ens_lbl,
        'confidence':        round(float(ens[e_idx])*100,2),
        'rf_activity':       rf_lbl,
        'rf_confidence':     round(float(rf_p[rf_idx])*100,2),
        'lstm_activity':     lstm_lbl,
        'lstm_confidence':   round(float(lstm_p[lstm_idx])*100,2),
        'all_probabilities': {l:round(float(p)*100,2) for l,p in zip(all_lbls[:n],ens)},
        'demo': False,
    }


def gen_window(hint: str) -> np.ndarray:
    p = SIM_PROFILES.get(hint.lower(), SIM_PROFILES['walking'])
    t = np.linspace(0,1,50)
    raw = np.column_stack([
        np.random.normal(0,    p['std'],      50)+p['std']*0.5*np.sin(2*np.pi*p['freq']*t),
        np.random.normal(0,    p['std'],      50)+p['std']*0.3*np.cos(2*np.pi*p['freq']*t),
        np.random.normal(p['z'],p['std']*0.5,50),
        np.random.normal(0,    p['std']*0.3, 50),
        np.random.normal(0,    p['std']*0.3, 50),
        np.random.normal(0,    p['std']*0.2, 50),
    ]).astype(np.float32)
    if raw.shape[1] < n_features:
        pad = np.zeros((50, n_features-raw.shape[1]), dtype=np.float32)
        raw = np.hstack([raw, pad])
    return raw[:,:n_features]


@app.route('/health')
def health():
    return jsonify({
        'status':        'ok',
        'models_loaded': models_loaded,
        'classes':       label_classes,
        'rf_exists':     os.path.exists(RF_PATH),
        'lstm_exists':   os.path.exists(LSTM_PATH),
        'accuracy':      model_accuracy,
        'history_count': len(pred_history),
        'n_features':    n_features,
    })

@app.route('/activities')
def activities():
    return jsonify({'activities': label_classes})

@app.route('/predict', methods=['POST'])
def predict():
    t0     = time.time()
    body   = request.get_json(force=True)
    sensor = np.array(body.get('sensor_data',[]), dtype=np.float32)
    if not models_loaded or sensor.ndim!=2 or sensor.shape[0]<50:
        result = demo_predict(label_classes)
    else:
        try: result = real_predict(sensor[-50:])
        except Exception as e:
            import traceback; traceback.print_exc()
            return jsonify({'error':str(e)}), 500
    result['latency_ms'] = round((time.time()-t0)*1000,1)
    result['timestamp']  = int(time.time()*1000)
    pred_history.appendleft(result)
    return jsonify(result)

@app.route('/predict/upload', methods=['POST'])
def predict_upload():
    t0 = time.time()
    if 'file' not in request.files:
        return jsonify({'error':'No file uploaded'}), 400
    f = request.files['file']
    if not f.filename.lower().endswith('.csv'):
        return jsonify({'error':'Only .csv files accepted'}), 400
    try:
        df = pd.read_csv(f, on_bad_lines='skip')
        df.columns = [str(c).strip().lower() for c in df.columns]

        # Remove non-numeric columns
        SKIP = {'activity','label','class','timestamp','time','user','subject'}
        s_cols = [c for c in df.columns
                  if c not in SKIP and pd.api.types.is_numeric_dtype(df[c])]
        arr = df[s_cols].dropna().values.astype(np.float32)

        if arr.shape[1] < 3:
            return jsonify({'error':f'Only {arr.shape[1]} numeric columns. Need ≥3.'}), 400
        if len(arr) < 50:
            return jsonify({'error':f'Only {len(arr)} rows. Need ≥50.'}), 400

        preds = []
        for i in range(0, len(arr)-50+1, 50):
            if len(preds)>=300: break
            win = arr[i:i+50]
            try:
                r = real_predict(win) if models_loaded else demo_predict(label_classes)
                preds.append({'window':len(preds),'activity':r['activity'],'confidence':r['confidence']})
            except Exception: continue

        if not preds:
            return jsonify({'error':'No valid predictions. Check CSV format.'}), 400

        from collections import Counter
        counts = Counter(p['activity'] for p in preds)
        dist   = {k:round(v/len(preds)*100,1) for k,v in counts.most_common()}

        return jsonify({
            'total_samples':  len(arr),
            'total_windows':  len(preds),
            'sensor_columns': s_cols,
            'predictions':    preds[:100],
            'distribution':   dist,
            'top_activity':   counts.most_common(1)[0][0],
            'avg_confidence': round(sum(p['confidence'] for p in preds)/len(preds),1),
            'latency_ms':     round((time.time()-t0)*1000,1),
            'demo':           not models_loaded,
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error':str(e)}), 500

@app.route('/simulate')
def simulate():
    hint   = request.args.get('activity','walking')
    window = gen_window(hint)
    result = real_predict(window) if models_loaded else demo_predict(label_classes)
    result['simulated_for'] = hint
    result['timestamp']     = int(time.time()*1000)
    pred_history.appendleft(result)
    return jsonify(result)

@app.route('/history')
def history():
    n = int(request.args.get('n',50))
    return jsonify({'history':list(pred_history)[:n],'accuracy':model_accuracy})


if __name__ == '__main__':
    print("\n"+"="*58)
    print("  🚀  HAR Sensor API  ·  http://localhost:5000")
    print("  GET  /health          Status + accuracy")
    print("  GET  /activities      Class list")
    print("  POST /predict         Sensor JSON → prediction")
    print("  POST /predict/upload  CSV → batch predictions")
    print("  GET  /simulate        Demo window")
    print("  GET  /history         Recent log")
    print("="*58+"\n")
    app.run(debug=True, port=5000, host='0.0.0.0')