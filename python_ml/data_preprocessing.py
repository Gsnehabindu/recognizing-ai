"""
Data Preprocessing — HAR System
Works with WISDM-51 Kaggle CSV or the generated extended dataset.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class HARDataPreprocessor:
    def __init__(self, sequence_length=50):
        self.sequence_length = sequence_length
        self.scaler          = StandardScaler()
        self.label_encoder   = LabelEncoder()
        self.feature_names   = None
        self.activity_labels = None

    def load_data(self, file_path):
        print(f"\n📂 Loading: {file_path}")
        df = pd.read_csv(file_path)
        print(f"   Raw shape: {df.shape}")

        # Normalise column names
        df.columns = [str(c).strip().lower().replace(' ', '_').replace('-', '_')
                      for c in df.columns]

        # Rename activity column if needed
        for c in ['label', 'class', 'activity_label', 'activitylabel']:
            if c in df.columns and 'activity' not in df.columns:
                df.rename(columns={c: 'activity'}, inplace=True)

        # Rename sensor columns
        axis_map = {
            'acc_x':  ['x_accel', 'accel_x', 'ax', 'accelerometer_x', 'x'],
            'acc_y':  ['y_accel', 'accel_y', 'ay', 'accelerometer_y', 'y'],
            'acc_z':  ['z_accel', 'accel_z', 'az', 'accelerometer_z', 'z'],
            'gyro_x': ['gyr_x',  'gyroscope_x', 'gx', 'rx'],
            'gyro_y': ['gyr_y',  'gyroscope_y', 'gy', 'ry'],
            'gyro_z': ['gyr_z',  'gyroscope_z', 'gz', 'rz'],
        }
        for std, alts in axis_map.items():
            if std not in df.columns:
                for a in alts:
                    if a in df.columns:
                        df.rename(columns={a: std}, inplace=True)
                        break

        # Add dummy gyro columns if only accelerometer data
        for g in ['gyro_x', 'gyro_y', 'gyro_z']:
            if g not in df.columns:
                df[g] = 0.0

        # Last resort: treat last column as activity
        if 'activity' not in df.columns:
            df.rename(columns={df.columns[-1]: 'activity'}, inplace=True)

        df['activity'] = df['activity'].astype(str).str.strip()

        print(f"   Activities ({df['activity'].nunique()}):")
        for act, cnt in df['activity'].value_counts().items():
            print(f"     {act:<22} {cnt:>6,} samples")
        return df

    def handle_missing_values(self, df):
        n = df.isnull().sum().sum()
        if n > 0:
            print(f"\n⚠️  {n} missing values → filling...")
            df = df.fillna(method='ffill').fillna(method='bfill')
        return df

    def extract_sensor_features(self, df, sensor_cols):
        self.feature_names = sensor_cols
        return df[sensor_cols].values, df['activity'].values

    def normalize_features(self, X_train, X_test):
        return self.scaler.fit_transform(X_train), self.scaler.transform(X_test)

    def encode_labels(self, y_train, y_test):
        y_tr = self.label_encoder.fit_transform(y_train)
        y_te = self.label_encoder.transform(y_test)
        self.activity_labels = self.label_encoder.classes_
        print(f"\n🏷️  {len(self.activity_labels)} classes: {list(self.activity_labels)}")
        return y_tr, y_te

    def create_sequences(self, X, y, sequence_length=None):
        sl = sequence_length or self.sequence_length
        seqs, labels = [], []
        for i in range(len(X) - sl + 1):
            seqs.append(X[i:i + sl])
            labels.append(y[i + sl - 1])
        return np.array(seqs), np.array(labels)

    def preprocess_pipeline(self, file_path, test_size=0.2, random_state=42):
        df = self.load_data(file_path)
        df = self.handle_missing_values(df)

        SKIP = {'activity', 'timestamp', 'time', 'user', 'subject',
                'unnamed:_0', 'unnamed: 0', 'index', 'id'}
        sensor_cols = [c for c in df.columns
                       if c not in SKIP and pd.api.types.is_numeric_dtype(df[c])]
        print(f"\n📡 Sensor columns: {sensor_cols}")

        X, y = self.extract_sensor_features(df, sensor_cols)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y)

        X_tr_s, X_te_s = self.normalize_features(X_tr, X_te)
        y_tr_e, y_te_e = self.encode_labels(y_tr, y_te)

        X_tr_seq, y_tr_seq = self.create_sequences(X_tr_s, y_tr_e)
        X_te_seq, y_te_seq = self.create_sequences(X_te_s, y_te_e)

        print(f"\n✅ Done  |  Train: {len(X_tr_s):,}  "
              f"Test: {len(X_te_s):,}  LSTM seq: {X_tr_seq.shape}")

        return {
            'X_train': X_tr_s,       'X_test': X_te_s,
            'y_train': y_tr_e,       'y_test': y_te_e,
            'X_train_seq': X_tr_seq, 'X_test_seq': X_te_seq,
            'y_train_seq': y_tr_seq, 'y_test_seq': y_te_seq,
            'feature_names':   self.feature_names,
            'activity_labels': self.activity_labels,
            'scaler':          self.scaler,
            'label_encoder':   self.label_encoder,
        }