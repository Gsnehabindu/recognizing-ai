"""
Feature Engineering Module for HAR
Extracts statistical features from time-series sensor data for Random Forest model.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks


class HARFeatureExtractor:
    """
    Extracts statistical and signal-based features from time-series sensor data.

    Why different features for different models?
    - Random Forest: Works best with tabular, statistical features (mean, std, etc.)
      These capture the overall characteristics of each activity window.
    - LSTM: Works directly with sequential data, learning temporal patterns
      automatically from the raw time-series.
    """

    def __init__(self, window_size=50):
        """
        Initialize feature extractor.

        Args:
            window_size (int): Size of sliding window for feature extraction
        """
        self.window_size = window_size

    def extract_time_domain_features(self, window):
        """
        Extract time-domain statistical features from a window of data.

        Args:
            window (np.ndarray): Window of sensor readings (window_size, n_features)

        Returns:
            dict: Dictionary of extracted features
        """
        features = {}

        for i in range(window.shape[1]):
            axis_data = window[:, i]
            prefix = f'axis_{i}'

            # Basic statistics
            features[f'{prefix}_mean']   = np.mean(axis_data)
            features[f'{prefix}_std']    = np.std(axis_data)
            features[f'{prefix}_min']    = np.min(axis_data)
            features[f'{prefix}_max']    = np.max(axis_data)
            features[f'{prefix}_median'] = np.median(axis_data)
            features[f'{prefix}_range']  = np.max(axis_data) - np.min(axis_data)

            # Advanced statistics
            features[f'{prefix}_variance'] = np.var(axis_data)
            features[f'{prefix}_rms']      = np.sqrt(np.mean(axis_data ** 2))
            features[f'{prefix}_skewness'] = stats.skew(axis_data)
            features[f'{prefix}_kurtosis'] = stats.kurtosis(axis_data)

            # Percentiles
            features[f'{prefix}_25percentile'] = np.percentile(axis_data, 25)
            features[f'{prefix}_75percentile'] = np.percentile(axis_data, 75)
            features[f'{prefix}_iqr']          = (
                np.percentile(axis_data, 75) - np.percentile(axis_data, 25)
            )

            # Zero crossing rate (useful for detecting repetitive motions)
            zero_crossings = np.where(np.diff(np.sign(axis_data)))[0]
            features[f'{prefix}_zero_crossing_rate'] = (
                len(zero_crossings) / len(axis_data)
            )

            # Mean absolute deviation
            features[f'{prefix}_mad'] = np.mean(
                np.abs(axis_data - np.mean(axis_data))
            )

        return features

    def extract_frequency_domain_features(self, window):
        """
        Extract frequency-domain features using FFT.

        Args:
            window (np.ndarray): Window of sensor readings

        Returns:
            dict: Dictionary of frequency features
        """
        features = {}

        for i in range(window.shape[1]):
            axis_data = window[:, i]
            prefix    = f'axis_{i}'

            # Compute FFT
            fft_values    = np.fft.fft(axis_data)
            fft_magnitude = np.abs(fft_values)
            fft_freq      = np.fft.fftfreq(len(axis_data))

            # Only consider positive frequencies
            pos_idx       = fft_freq > 0
            fft_magnitude = fft_magnitude[pos_idx]
            fft_freq      = fft_freq[pos_idx]

            features[f'{prefix}_fft_mean'] = np.mean(fft_magnitude)
            features[f'{prefix}_fft_std']  = np.std(fft_magnitude)
            features[f'{prefix}_fft_max']  = np.max(fft_magnitude)

            # Dominant frequency
            if len(fft_magnitude) > 0:
                dom_idx = np.argmax(fft_magnitude)
                features[f'{prefix}_dominant_freq']           = fft_freq[dom_idx]
                features[f'{prefix}_dominant_freq_magnitude'] = fft_magnitude[dom_idx]
            else:
                features[f'{prefix}_dominant_freq']           = 0
                features[f'{prefix}_dominant_freq_magnitude'] = 0

            # Spectral energy
            features[f'{prefix}_spectral_energy'] = np.sum(fft_magnitude ** 2)

        return features

    def extract_correlation_features(self, window):
        """
        Extract correlation features between different sensor axes.

        Args:
            window (np.ndarray): Window of sensor readings

        Returns:
            dict: Dictionary of correlation features
        """
        features = {}

        if window.shape[1] >= 2:
            corr_matrix = np.corrcoef(window.T)
            for i in range(window.shape[1]):
                for j in range(i + 1, window.shape[1]):
                    features[f'corr_axis_{i}_axis_{j}'] = corr_matrix[i, j]

        return features

    def extract_signal_magnitude_features(self, window):
        """
        Extract signal magnitude area and vector magnitude features.

        Args:
            window (np.ndarray): Window of sensor readings

        Returns:
            dict: Dictionary of magnitude features
        """
        features = {}

        # Signal Magnitude Area (SMA)
        features['sma'] = np.sum(np.abs(window)) / len(window)

        # Signal Vector Magnitude (SVM) — uses first 3 axes (accelerometer)
        if window.shape[1] >= 3:
            svm = np.sqrt(np.sum(window[:, :3] ** 2, axis=1))
            features['svm_mean'] = np.mean(svm)
            features['svm_std']  = np.std(svm)
            features['svm_max']  = np.max(svm)
            features['svm_min']  = np.min(svm)

        return features

    def extract_peak_features(self, window):
        """
        Extract features related to peaks in the signal.

        Args:
            window (np.ndarray): Window of sensor readings

        Returns:
            dict: Dictionary of peak features
        """
        features = {}

        for i in range(window.shape[1]):
            axis_data = window[:, i]
            prefix    = f'axis_{i}'

            peaks, _ = find_peaks(axis_data)
            features[f'{prefix}_num_peaks'] = len(peaks)

            if len(peaks) > 1:
                features[f'{prefix}_avg_peak_distance'] = np.mean(np.diff(peaks))
            else:
                features[f'{prefix}_avg_peak_distance'] = 0

        return features

    def extract_all_features(self, window):
        """
        Extract ALL features from a window.

        Args:
            window (np.ndarray): Window of sensor readings (window_size, n_features)

        Returns:
            dict: Dictionary containing all features
        """
        all_features = {}
        all_features.update(self.extract_time_domain_features(window))
        all_features.update(self.extract_frequency_domain_features(window))
        all_features.update(self.extract_correlation_features(window))
        all_features.update(self.extract_signal_magnitude_features(window))
        all_features.update(self.extract_peak_features(window))
        return all_features

    def create_feature_dataset(self, X, y, stride=25):
        """
        Create a feature dataset from time-series data using sliding windows.

        Args:
            X      (np.ndarray): Time-series data (samples, features)
            y      (np.ndarray): Labels (samples,)
            stride (int):        Stride for sliding window

        Returns:
            tuple: Feature dataframe and labels array
        """
        feature_list = []
        label_list   = []

        print(f"Extracting features — window={self.window_size}, stride={stride}...")

        for i in range(0, len(X) - self.window_size + 1, stride):
            window = X[i:i + self.window_size]
            label  = y[i + self.window_size - 1]
            feature_list.append(self.extract_all_features(window))
            label_list.append(label)

        feature_df = pd.DataFrame(feature_list)
        labels     = np.array(label_list)

        print(f"Feature dataset shape : {feature_df.shape}")
        print(f"Number of features    : {len(feature_df.columns)}")

        return feature_df, labels

    def prepare_rf_features(self, X_train, X_test, y_train, y_test, stride=25):
        """
        Prepare features specifically for the Random Forest model.

        Args:
            X_train (np.ndarray): Training data
            X_test  (np.ndarray): Testing data
            y_train (np.ndarray): Training labels
            y_test  (np.ndarray): Testing labels
            stride  (int):        Stride for sliding window

        Returns:
            dict: Dictionary with prepared features for RF
        """
        print("\n" + "=" * 55)
        print("PREPARING FEATURES FOR RANDOM FOREST")
        print("=" * 55)

        X_train_feat, y_train_feat = self.create_feature_dataset(
            X_train, y_train, stride=stride)
        X_test_feat,  y_test_feat  = self.create_feature_dataset(
            X_test,  y_test,  stride=stride)

        feature_names = X_train_feat.columns.tolist()

        print(f"\n✅ Feature extraction complete")
        print(f"   Training samples : {len(X_train_feat)}")
        print(f"   Testing samples  : {len(X_test_feat)}")

        return {
            'X_train_rf':   X_train_feat.values,
            'X_test_rf':    X_test_feat.values,
            'y_train_rf':   y_train_feat,
            'y_test_rf':    y_test_feat,
            'feature_names': feature_names,
        }