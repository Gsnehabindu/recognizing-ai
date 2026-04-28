"""
Evaluation and Visualization Module for HAR
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
import pandas as pd
import os


class HAREvaluator:
    def __init__(self, activity_labels):
        self.activity_labels = activity_labels

    def calculate_metrics(self, y_true, y_pred, model_name="Model"):
        print(f"\n{'='*55}")
        print(f"{model_name.upper()} — EVALUATION")
        print(f"{'='*55}")

        accuracy  = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall    = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1        = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        print(f"\nOverall Metrics:")
        print(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
        print(f"  Precision : {precision:.4f}")
        print(f"  Recall    : {recall:.4f}")
        print(f"  F1-Score  : {f1:.4f}")

        print(f"\nClassification Report:")
        print(classification_report(y_true, y_pred,
                                    target_names=self.activity_labels,
                                    zero_division=0))

        return {
            'accuracy':  accuracy,
            'precision': precision,
            'recall':    recall,
            'f1_score':  f1,
        }

    def plot_confusion_matrix(self, y_true, y_pred,
                               model_name="Model", save_path=None):
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        plt.figure(figsize=(max(10, len(self.activity_labels)), 8))
        sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='Blues',
                    xticklabels=self.activity_labels,
                    yticklabels=self.activity_labels,
                    cbar_kws={'label': 'Percentage (%)'})
        plt.title(f'Confusion Matrix — {model_name}', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()

    def plot_training_history(self, history, save_path=None):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(history.history['accuracy'],     label='Train', linewidth=2)
        axes[0].plot(history.history['val_accuracy'], label='Val',   linewidth=2)
        axes[0].set_title('Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        axes[1].plot(history.history['loss'],     label='Train', linewidth=2)
        axes[1].plot(history.history['val_loss'], label='Val',   linewidth=2)
        axes[1].set_title('Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()

    def plot_model_comparison(self, results_dict, save_path=None):
        models      = list(results_dict.keys())
        metric_keys = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_names= ['Accuracy', 'Precision', 'Recall', 'F1-Score']

        fig, ax = plt.subplots(figsize=(12, 6))
        x     = np.arange(len(metric_keys))
        width = 0.25

        for i, model in enumerate(models):
            values = [results_dict[model][m] for m in metric_keys]
            bars   = ax.bar(x + i * width, values, width, label=model, alpha=0.85)
            ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)

        ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score',  fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width)
        ax.set_xticklabels(metric_names)
        ax.legend(); ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1.15])
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()

    def plot_feature_importance(self, importance_df, top_n=20, save_path=None):
        top = importance_df.head(top_n)
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top)), top['importance'], alpha=0.85)
        plt.yticks(range(len(top)), top['feature'])
        plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
        plt.title(f'Top {top_n} Feature Importances (Random Forest)',
                  fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()

    def plot_sensor_signals(self, X, y, activity_labels,
                            sample_idx=0, sensor_names=None,
                            duration=100, save_path=None):
        n_sensors = X.shape[1]
        if sensor_names is None:
            sensor_names = [f'Sensor {i+1}' for i in range(n_sensors)]

        sample_data   = X[sample_idx:sample_idx + duration]
        sample_labels = y[sample_idx:sample_idx + duration]

        fig, axes = plt.subplots(n_sensors, 1, figsize=(14, 2.5 * n_sensors))
        if n_sensors == 1:
            axes = [axes]

        time   = np.arange(duration)
        colors = plt.cm.Set3(np.linspace(0, 1, len(activity_labels)))

        for i, ax in enumerate(axes):
            ax.plot(time, sample_data[:, i], linewidth=1.5, color='steelblue')
            ax.set_ylabel(sensor_names[i], fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)

            for lbl in np.unique(sample_labels):
                idx = np.where(sample_labels == lbl)[0]
                if len(idx) > 0:
                    ax.axvspan(idx[0], idx[-1], alpha=0.2,
                               color=colors[lbl],
                               label=activity_labels[lbl])
            if i == 0:
                ax.legend(loc='upper right', fontsize=9)
                ax.set_title('Sensor Signals', fontsize=14, fontweight='bold')
            if i == n_sensors - 1:
                ax.set_xlabel('Time Step', fontsize=10)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()