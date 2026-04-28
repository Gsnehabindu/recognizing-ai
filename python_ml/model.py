"""
Hybrid Model Architecture for HAR
Combines Random Forest and LSTM for robust activity recognition.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (LSTM, Dense, Dropout,
                                     BatchNormalization, Bidirectional)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                        ModelCheckpoint)
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')


# ── Random Forest ─────────────────────────────────────────────────────────────
class RandomForestModel:
    def __init__(self, n_estimators=200, max_depth=20, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
            class_weight='balanced'
        )

    def train(self, X_train, y_train):
        print("\nTraining Random Forest...")
        self.model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, self.model.predict(X_train))
        print(f"Training Accuracy: {train_acc:.4f}")

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def get_feature_importance(self, feature_names):
        import pandas as pd
        return pd.DataFrame({
            'feature':    feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

    # Make the RF model picklable by exposing classes_
    @property
    def classes_(self):
        return self.model.classes_


# ── LSTM ──────────────────────────────────────────────────────────────────────
class LSTMModel:
    def __init__(self, input_shape, num_classes, lstm_units=None):
        if lstm_units is None:
            lstm_units = [128, 64]
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.lstm_units  = lstm_units
        self.model       = None
        self.history     = None

    def build_model(self):
        print("\nBuilding Bidirectional LSTM model...")
        model = Sequential([
            Bidirectional(LSTM(self.lstm_units[0], return_sequences=True),
                          input_shape=self.input_shape),
            BatchNormalization(),
            Dropout(0.3),

            Bidirectional(LSTM(self.lstm_units[1])),
            BatchNormalization(),
            Dropout(0.3),

            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),

            Dense(self.num_classes, activation='softmax')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        self.model = model
        model.summary()
        return model

    def train(self, X_train, y_train, X_val, y_val,
              epochs=50, batch_size=32):
        print("\nTraining LSTM...")
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=5, min_lr=1e-7, verbose=1),
            ModelCheckpoint('models/best_lstm_model.h5',
                            monitor='val_accuracy',
                            save_best_only=True, verbose=0),
        ]
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        self.history = history
        return history

    def predict(self, X):
        preds = self.model.predict(X, verbose=0)
        return np.argmax(preds, axis=1)

    def predict_proba(self, X):
        return self.model.predict(X, verbose=0)


# ── Hybrid Ensemble ───────────────────────────────────────────────────────────
class HybridEnsembleModel:
    def __init__(self, rf_model, lstm_model,
                 rf_weight=0.5, lstm_weight=0.5):
        self.rf_model   = rf_model
        self.lstm_model = lstm_model

        total = rf_weight + lstm_weight
        self.rf_weight   = rf_weight   / total
        self.lstm_weight = lstm_weight / total

        print(f"\nHybrid Ensemble — RF: {self.rf_weight:.2f} "
              f"| LSTM: {self.lstm_weight:.2f}")

    def predict(self, X_rf, X_lstm):
        rf_proba   = self.rf_model.predict_proba(X_rf)
        lstm_proba = self.lstm_model.predict_proba(X_lstm)
        n          = min(rf_proba.shape[1], lstm_proba.shape[1])
        ensemble   = (self.rf_weight   * rf_proba[:, :n]
                    + self.lstm_weight * lstm_proba[:, :n])
        return np.argmax(ensemble, axis=1)

    def predict_with_details(self, X_rf, X_lstm):
        rf_pred    = self.rf_model.predict(X_rf)
        rf_proba   = self.rf_model.predict_proba(X_rf)
        lstm_pred  = self.lstm_model.predict(X_lstm)
        lstm_proba = self.lstm_model.predict_proba(X_lstm)
        n          = min(rf_proba.shape[1], lstm_proba.shape[1])
        ensemble   = (self.rf_weight   * rf_proba[:, :n]
                    + self.lstm_weight * lstm_proba[:, :n])
        return {
            'rf_predictions':    rf_pred,
            'rf_probabilities':  rf_proba,
            'lstm_predictions':  lstm_pred,
            'lstm_probabilities':lstm_proba,
            'ensemble_predictions':  np.argmax(ensemble, axis=1),
            'ensemble_probabilities': ensemble,
        }