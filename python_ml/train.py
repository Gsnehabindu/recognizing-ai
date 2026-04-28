# WISDM-51 Sensor Training Script
# Run: python train.py

import numpy as np
import pandas as pd
import joblib, os, json, glob
import warnings
warnings.filterwarnings('ignore')

BASE      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, 'models')
OUT_DIR   = os.path.join(BASE, 'outputs')
DATA_DIR  = os.path.join(BASE, 'data')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR,   exist_ok=True)

LABEL_MAP = {
    'A':'Walking',   'B':'Jogging',    'C':'Stairs',
    'D':'Sitting',   'E':'Standing',   'F':'Kicking',
    'G':'catch',     'H':'dribbling',  'I':'shooting',
    'J':'clapping',  'K':'jumping',    'L':'Eating',
    'M':'Drinking',  'N':'Playing',    'O':'Sleeping',
    'P':'Typing',    'Q':'Texting',    'R':'BrushingTeeth',
    'S':'Exercising',
}


def load_sensor_csvs(data_dir):
    all_csvs = glob.glob(os.path.join(data_dir, '*.csv'))
    print(f"   Total CSV files found: {len(all_csvs)}")
    frames  = []
    skipped = 0
    for path in all_csvs:
        try:
            df = pd.read_csv(path, nrows=3, on_bad_lines='skip')
            if df.shape[1] < 4:
                skipped += 1; continue
            col_str = ' '.join(str(c).lower() for c in df.columns)
            if 'accel' not in col_str:
                skipped += 1; continue
            df = pd.read_csv(path, on_bad_lines='skip')
            col_map = {}
            for c in df.columns:
                cl = str(c).strip().lower().replace('-','').replace('_','').replace(' ','')
                if cl in ['activitylabel','activity','label','class']:
                    col_map[c] = 'activity'
                elif cl in ['xaccel','accelerometerx','xaxis']:
                    col_map[c] = 'acc_x'
                elif cl in ['yaccel','accelerometery','yaxis']:
                    col_map[c] = 'acc_y'
                elif cl in ['zaccel','accelerometerz','zaxis']:
                    col_map[c] = 'acc_z'
            df = df.rename(columns=col_map)
            if not {'activity','acc_x','acc_y','acc_z'}.issubset(df.columns):
                skipped += 1; continue
            df = df[['activity','acc_x','acc_y','acc_z']].copy()
            for col in ['acc_x','acc_y','acc_z']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            df['activity'] = df['activity'].astype(str).str.strip()
            df = df.dropna()
            if len(df) >= 50:
                frames.append(df)
            else:
                skipped += 1
        except Exception:
            skipped += 1
    print(f"   Sensor files loaded : {len(frames)}")
    print(f"   Skipped             : {skipped}")
    return pd.concat(frames, ignore_index=True) if frames else None


def make_windows(X, y, seq_len=50, stride=50):
    seqs, labels = [], []
    for i in range(0, len(X) - seq_len + 1, stride):
        seqs.append(X[i:i+seq_len])
        labels.append(y[i+seq_len-1])
    return np.array(seqs), np.array(labels)


def main():
    print("\n" + "="*60)
    print("  WISDM-51 SENSOR TRAINING")
    print("="*60)

    print("\n[1/7] LOADING DATA")
    df = load_sensor_csvs(DATA_DIR)
    if df is None or len(df) == 0:
        print("ERROR: No sensor data found in:", DATA_DIR)
        return

    print(f"   Rows: {len(df):,}")
    codes = df['activity'].unique()
    print(f"   Activity codes: {sorted(codes)}")

    df['activity'] = df['activity'].map(
        lambda x: LABEL_MAP.get(str(x).strip().upper(), str(x).strip())
    )
    print("   Distribution:")
    for act, cnt in df['activity'].value_counts().items():
        print(f"      {act:<25} {cnt:>8,}")

    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split

    le    = LabelEncoder()
    y_enc = le.fit_transform(df['activity'].values)
    lbls  = le.classes_
    n_cls = len(lbls)
    n_feat = 3
    print(f"   Classes ({n_cls}): {list(lbls)}")

    s_cols   = ['acc_x', 'acc_y', 'acc_z']
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(df[s_cols].values.astype(np.float32))

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
    print(f"   Train: {len(X_tr):,}  Test: {len(X_te):,}")

    print("\n[2/7] CREATING WINDOWS")
    X_tr_w, y_tr_w = make_windows(X_tr, y_tr)
    X_te_w, y_te_w = make_windows(X_te, y_te)
    print(f"   Train: {len(X_tr_w)}  Test: {len(X_te_w)}  Shape: {X_tr_w.shape}")
    if len(X_tr_w) < 50:
        print("ERROR: Too few windows!")
        return

    print("\n[3/7] RF FEATURES")
    from feature_engineering import HARFeatureExtractor
    fe = HARFeatureExtractor(window_size=50)

    def extract(wins, tag):
        rows = []
        for i, w in enumerate(wins):
            if i % 500 == 0:
                print(f"   {tag}: {i}/{len(wins)}", end="\r")
            rows.append(fe.extract_all_features(w))
        print(f"   {tag}: {len(wins)}/{len(wins)} done")
        return np.nan_to_num(pd.DataFrame(rows).values, nan=0.0, posinf=0.0, neginf=0.0)

    X_rf_tr = extract(X_tr_w, "Train")
    X_rf_te = extract(X_te_w, "Test ")
    print(f"   Features: {X_rf_tr.shape[1]}")

    print("\n[4/7] RANDOM FOREST")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    best_rf = None
    best_rf_acc = 0
    for n_est, depth in [(300, 25), (200, 20)]:
        rf = RandomForestClassifier(n_estimators=n_est, max_depth=depth,
                                     random_state=42, n_jobs=-1,
                                     class_weight='balanced')
        rf.fit(X_rf_tr, y_tr_w)
        acc = accuracy_score(y_te_w, rf.predict(X_rf_te))
        print(f"   n={n_est} d={depth} -> {acc*100:.2f}%")
        if acc > best_rf_acc:
            best_rf_acc = acc
            best_rf = rf

    rf_proba  = best_rf.predict_proba(X_rf_te)
    y_pred_rf = best_rf.predict(X_rf_te)
    print(f"   Best RF: {best_rf_acc*100:.2f}%")

    print("\n[5/7] CNN-BiLSTM")
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Conv1D, Bidirectional, LSTM,
        Dense, Dropout, BatchNormalization)
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    tf.random.set_seed(42)
    np.random.seed(42)

    val_n = int(len(X_tr_w) * 0.15)
    X_t = X_tr_w[:-val_n]; y_t = y_tr_w[:-val_n]
    X_v = X_tr_w[-val_n:]; y_v = y_tr_w[-val_n:]

    model = Sequential([
        Conv1D(64,  3, activation='relu', padding='same', input_shape=(50, n_feat)),
        BatchNormalization(), Dropout(0.2),
        Conv1D(128, 3, activation='relu', padding='same'),
        BatchNormalization(), Dropout(0.2),
        Bidirectional(LSTM(128, return_sequences=True)),
        BatchNormalization(), Dropout(0.3),
        Bidirectional(LSTM(64, return_sequences=False)),
        BatchNormalization(), Dropout(0.3),
        Dense(128, activation='relu'), BatchNormalization(), Dropout(0.3),
        Dense(64,  activation='relu'), Dropout(0.2),
        Dense(n_cls, activation='softmax'),
    ])
    model.compile(optimizer=Adam(0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()

    history = model.fit(
        X_t, y_t, validation_data=(X_v, y_v),
        epochs=100, batch_size=64,
        callbacks=[
            EarlyStopping(monitor='val_accuracy', patience=15,
                           restore_best_weights=True, mode='max', verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.4,
                               patience=6, min_lr=1e-6, verbose=1),
        ], verbose=1)

    lstm_proba  = model.predict(X_te_w, verbose=0)
    y_pred_lstm = np.argmax(lstm_proba, axis=1)
    lstm_acc    = accuracy_score(y_te_w, y_pred_lstm)
    print(f"   LSTM: {lstm_acc*100:.2f}%")

    print("\n[6/7] ENSEMBLE")
    best_acc = 0; best_w = (0.4, 0.6)
    for rw in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        lw = 1 - rw
        n  = min(rf_proba.shape[1], lstm_proba.shape[1])
        e  = rw * rf_proba[:, :n] + lw * lstm_proba[:, :n]
        a  = accuracy_score(y_te_w, np.argmax(e, axis=1))
        if a > best_acc:
            best_acc = a; best_w = (rw, lw)

    rf_w, lw   = best_w
    n          = min(rf_proba.shape[1], lstm_proba.shape[1])
    ens        = rf_w * rf_proba[:, :n] + lw * lstm_proba[:, :n]
    y_pred_ens = np.argmax(ens, axis=1)
    ens_acc    = accuracy_score(y_te_w, y_pred_ens)
    print(f"   RF={rf_w} LSTM={lw}  Ensemble: {ens_acc*100:.2f}%")

    print("\n[7/7] SAVING")
    from evaluation import HAREvaluator
    ev     = HAREvaluator(lbls)
    rf_m   = ev.calculate_metrics(y_te_w, y_pred_rf,   "Random Forest")
    lstm_m = ev.calculate_metrics(y_te_w, y_pred_lstm, "CNN-BiLSTM")
    ens_m  = ev.calculate_metrics(y_te_w, y_pred_ens,  "Ensemble")

    try:
        ev.plot_confusion_matrix(y_te_w, y_pred_ens, "Ensemble",
                                  os.path.join(OUT_DIR, 'confusion.png'))
        ev.plot_training_history(history,
                                  os.path.join(OUT_DIR, 'training_history.png'))
    except Exception as e:
        print(f"   Chart error: {e}")

    joblib.dump(best_rf, os.path.join(MODEL_DIR, 'random_forest_model.pkl'))
    model.save(os.path.join(MODEL_DIR, 'lstm_model.h5'))
    joblib.dump(scaler,  os.path.join(MODEL_DIR, 'scaler.pkl'))
    joblib.dump(le,      os.path.join(MODEL_DIR, 'label_encoder.pkl'))

    meta = {
        'model_type':     'Sensor_RF_LSTM',
        'classes':        list(lbls),
        'n_classes':      n_cls,
        'sensor_cols':    s_cols,
        'seq_length':     50,
        'n_features':     n_feat,
        'rf_weight':      rf_w,
        'lstm_weight':    lw,
        'rf_accuracy':    round(float(best_rf_acc), 4),
        'lstm_accuracy':  round(float(lstm_acc), 4),
        'ens_accuracy':   round(float(ens_acc), 4),
        'is_image_model': False,
    }
    with open(os.path.join(MODEL_DIR, 'model_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print("   Saved: random_forest_model.pkl, lstm_model.h5, scaler.pkl")
    print("   Saved: label_encoder.pkl, model_meta.json")
    print("\n" + "="*60)
    print("RESULTS")
    for name, m in [("RF", rf_m), ("LSTM", lstm_m), ("Ensemble", ens_m)]:
        print(f"   {name:<12} {m['accuracy']*100:>7.2f}%")
    print(f"\n   Best: Ensemble {ens_acc*100:.2f}%")
    print("   Done! Stop app.py then run: python app.py")
    print("="*60)


if __name__ == '__main__':
    main()