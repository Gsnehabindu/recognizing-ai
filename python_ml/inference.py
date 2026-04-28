"""
Inference Script for Trained HAR Models
Use this to make predictions on new sensor data after training.
Usage: python inference.py
"""

import numpy as np
import pandas as pd
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import HARDataPreprocessor
from feature_engineering import HARFeatureExtractor


class HARPredictor:
    def __init__(self,
                 rf_model_path   = os.path.join('models', 'random_forest_model.pkl'),
                 lstm_model_path = os.path.join('models', 'lstm_model.h5'),
                 sequence_length = 50,
                 window_size     = 50):

        print("Loading trained models...")
        from tensorflow import keras
        self.rf_model   = joblib.load(rf_model_path)
        self.lstm_model = keras.models.load_model(lstm_model_path)
        print("✅ Models loaded!")

        self.preprocessor      = HARDataPreprocessor(sequence_length=sequence_length)
        self.feature_extractor = HARFeatureExtractor(window_size=window_size)
        self.sequence_length   = sequence_length
        self.window_size       = window_size

        self.activity_labels = (list(self.rf_model.classes_)
                                if hasattr(self.rf_model, 'classes_')
                                else ['Jogging','Walking','Stairs','Sitting','Standing',
                                      'Kicking','catch','dribbling','shooting',
                                      'clapping','jumping',
                                      'Eating','Drinking','Playing','Sleeping','Typing'])

    def predict_single_window(self, sensor_window):
        if len(sensor_window) < self.window_size:
            raise ValueError(f"Window needs {self.window_size} samples, got {len(sensor_window)}")

        window = np.array(sensor_window[-self.window_size:])

        # Random Forest
        feats    = self.feature_extractor.extract_all_features(window)
        feat_arr = np.nan_to_num(np.array(list(feats.values())).reshape(1, -1))
        rf_proba = self.rf_model.predict_proba(feat_arr)[0]
        rf_pred  = int(np.argmax(rf_proba))

        # LSTM
        lstm_input = window.reshape(1, self.sequence_length, -1)
        lstm_proba = self.lstm_model.predict(lstm_input, verbose=0)[0]
        lstm_pred  = int(np.argmax(lstm_proba))

        # Ensemble
        n              = min(len(rf_proba), len(lstm_proba))
        ensemble_proba = (rf_proba[:n] + lstm_proba[:n]) / 2
        ens_pred       = int(np.argmax(ensemble_proba))
        lbls           = self.activity_labels[:n]

        return {
            'rf_prediction':       lbls[rf_pred]   if rf_pred   < len(lbls) else '?',
            'rf_confidence':       float(rf_proba[rf_pred]),
            'rf_probabilities':    dict(zip(lbls, rf_proba[:n])),
            'lstm_prediction':     lbls[lstm_pred] if lstm_pred < len(lbls) else '?',
            'lstm_confidence':     float(lstm_proba[lstm_pred]),
            'lstm_probabilities':  dict(zip(lbls, lstm_proba[:n])),
            'ensemble_prediction': lbls[ens_pred],
            'ensemble_confidence': float(ensemble_proba[ens_pred]),
            'ensemble_probabilities': dict(zip(lbls, ensemble_proba)),
        }

    def predict_from_file(self, file_path, output_file='predictions.csv'):
        df          = pd.read_csv(file_path)
        sensor_cols = ['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z']
        sensor_cols = [c for c in sensor_cols if c in df.columns]
        sensor_data = df[sensor_cols].values

        predictions, confidences = [], []

        for i in range(self.window_size, len(sensor_data), self.window_size // 2):
            window = sensor_data[i - self.window_size:i]
            result = self.predict_single_window(window)
            predictions.append(result['ensemble_prediction'])
            confidences.append(result['ensemble_confidence'])

        results_df = pd.DataFrame({
            'sample_index':     range(self.window_size, len(sensor_data), self.window_size // 2),
            'predicted_activity': predictions,
            'confidence':       confidences,
        })
        results_df.to_csv(output_file, index=False)
        print(f"✅ Predictions saved to {output_file}")
        print("\nPrediction Summary:")
        print(results_df['predicted_activity'].value_counts())
        return results_df

    def predict_realtime(self, sensor_buffer):
        if len(sensor_buffer) < self.window_size:
            return "Collecting data..."
        result = self.predict_single_window(np.array(sensor_buffer))
        return f"{result['ensemble_prediction']} ({result['ensemble_confidence']*100:.1f}%)"


def demo_inference():
    print("=" * 65)
    print("  HAR INFERENCE DEMO")
    print("=" * 65)

    try:
        predictor = HARPredictor()
    except FileNotFoundError:
        print("\n❌ Model files not found in models/ folder.")
        print("   Run 'python train.py' first to train the models.")
        return

    # Single window prediction (random data)
    print("\nExample: Single Window Prediction")
    print("-" * 40)
    synthetic = np.random.randn(50, 6)
    result    = predictor.predict_single_window(synthetic)

    print(f"  Random Forest : {result['rf_prediction']}  "
          f"({result['rf_confidence']*100:.2f}%)")
    print(f"  LSTM          : {result['lstm_prediction']}  "
          f"({result['lstm_confidence']*100:.2f}%)")
    print(f"  Ensemble      : {result['ensemble_prediction']}  "
          f"({result['ensemble_confidence']*100:.2f}%)")

    print(f"\nTop 3 predictions:")
    top3 = sorted(result['ensemble_probabilities'].items(),
                  key=lambda x: x[1], reverse=True)[:3]
    for act, prob in top3:
        print(f"  {act:<15} {prob*100:5.2f}%")

    # Real-time simulation
    print("\nSimulating real-time stream...")
    buffer = np.random.randn(100, 6)
    for i in range(50, 100, 10):
        pred = predictor.predict_realtime(buffer[:i])
        print(f"  Frame {i:3d}: {pred}")

    print("\n✅ Demo complete!")


if __name__ == '__main__':
    demo_inference()