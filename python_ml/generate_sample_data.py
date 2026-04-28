"""
Generate Sample HAR Dataset
Creates a synthetic dataset for testing the HAR system.
For real applications, use the WISDM-51 Kaggle dataset.
Usage: python generate_sample_data.py
Output: har_dataset.csv
"""

import numpy as np
import pandas as pd
import os


def generate_activity_data(activity_name, n_samples=1000, seed=None):
    """
    Generate synthetic sensor data for a specific activity.
    """
    if seed is not None:
        np.random.seed(seed)

    # Activity-specific sensor patterns
    activity_patterns = {
        'eating': {
            'acc_x': {'mean': 0.5,  'std': 0.3, 'freq': 0.5},
            'acc_y': {'mean': -0.2, 'std': 0.4, 'freq': 0.3},
            'acc_z': {'mean': 9.8,  'std': 0.5, 'freq': 0.2},
            'gyro_x':{'mean': 0.1,  'std': 0.2, 'freq': 0.4},
            'gyro_y':{'mean': 0.0,  'std': 0.3, 'freq': 0.3},
            'gyro_z':{'mean': 0.0,  'std': 0.2, 'freq': 0.2},
        },
        'drinking': {
            'acc_x': {'mean': 0.3,  'std': 0.4, 'freq': 0.6},
            'acc_y': {'mean': 0.5,  'std': 0.5, 'freq': 0.4},
            'acc_z': {'mean': 9.5,  'std': 0.6, 'freq': 0.3},
            'gyro_x':{'mean': 0.2,  'std': 0.3, 'freq': 0.5},
            'gyro_y':{'mean': 0.1,  'std': 0.4, 'freq': 0.4},
            'gyro_z':{'mean': 0.0,  'std': 0.2, 'freq': 0.3},
        },
        'dancing': {
            'acc_x': {'mean': 1.5,  'std': 2.0, 'freq': 2.0},
            'acc_y': {'mean': 1.0,  'std': 2.5, 'freq': 2.5},
            'acc_z': {'mean': 10.0, 'std': 3.0, 'freq': 2.0},
            'gyro_x':{'mean': 1.0,  'std': 1.5, 'freq': 3.0},
            'gyro_y':{'mean': 0.8,  'std': 1.8, 'freq': 3.0},
            'gyro_z':{'mean': 0.5,  'std': 1.2, 'freq': 2.5},
        },
        'singing': {
            'acc_x': {'mean': 0.1,  'std': 0.2, 'freq': 0.3},
            'acc_y': {'mean': 0.0,  'std': 0.3, 'freq': 0.2},
            'acc_z': {'mean': 9.8,  'std': 0.4, 'freq': 0.2},
            'gyro_x':{'mean': 0.0,  'std': 0.1, 'freq': 0.2},
            'gyro_y':{'mean': 0.1,  'std': 0.2, 'freq': 0.3},
            'gyro_z':{'mean': 0.0,  'std': 0.1, 'freq': 0.2},
        },
        'walking': {
            'acc_x': {'mean': 0.5,  'std': 1.5, 'freq': 1.5},
            'acc_y': {'mean': 0.3,  'std': 1.0, 'freq': 1.0},
            'acc_z': {'mean': 9.5,  'std': 1.5, 'freq': 1.5},
            'gyro_x':{'mean': 0.3,  'std': 0.5, 'freq': 1.0},
            'gyro_y':{'mean': 0.2,  'std': 0.6, 'freq': 1.0},
            'gyro_z':{'mean': 0.1,  'std': 0.4, 'freq': 0.8},
        },
        'sitting': {
            'acc_x': {'mean': 0.0,  'std': 0.1, 'freq': 0.1},
            'acc_y': {'mean': 0.0,  'std': 0.1, 'freq': 0.1},
            'acc_z': {'mean': 9.8,  'std': 0.2, 'freq': 0.1},
            'gyro_x':{'mean': 0.0,  'std': 0.05,'freq': 0.1},
            'gyro_y':{'mean': 0.0,  'std': 0.05,'freq': 0.1},
            'gyro_z':{'mean': 0.0,  'std': 0.05,'freq': 0.1},
        },
        'jogging': {
            'acc_x': {'mean': 1.5,  'std': 3.0, 'freq': 2.5},
            'acc_y': {'mean': 1.0,  'std': 2.5, 'freq': 2.5},
            'acc_z': {'mean': 9.8,  'std': 3.0, 'freq': 2.0},
            'gyro_x':{'mean': 1.0,  'std': 1.5, 'freq': 3.0},
            'gyro_y':{'mean': 0.8,  'std': 1.8, 'freq': 3.0},
            'gyro_z':{'mean': 0.5,  'std': 1.2, 'freq': 2.5},
        },
        'standing': {
            'acc_x': {'mean': 0.1,  'std': 0.2, 'freq': 0.1},
            'acc_y': {'mean': 0.1,  'std': 0.2, 'freq': 0.1},
            'acc_z': {'mean': 9.8,  'std': 0.3, 'freq': 0.1},
            'gyro_x':{'mean': 0.0,  'std': 0.1, 'freq': 0.1},
            'gyro_y':{'mean': 0.0,  'std': 0.1, 'freq': 0.1},
            'gyro_z':{'mean': 0.0,  'std': 0.1, 'freq': 0.1},
        },
        'sleeping': {
            'acc_x': {'mean': 0.0,  'std': 0.05,'freq': 0.05},
            'acc_y': {'mean': 0.0,  'std': 0.05,'freq': 0.05},
            'acc_z': {'mean': 9.8,  'std': 0.1, 'freq': 0.05},
            'gyro_x':{'mean': 0.0,  'std': 0.02,'freq': 0.05},
            'gyro_y':{'mean': 0.0,  'std': 0.02,'freq': 0.05},
            'gyro_z':{'mean': 0.0,  'std': 0.02,'freq': 0.05},
        },
        'typing': {
            'acc_x': {'mean': 0.1,  'std': 0.3, 'freq': 1.5},
            'acc_y': {'mean': 0.1,  'std': 0.2, 'freq': 1.5},
            'acc_z': {'mean': 9.8,  'std': 0.3, 'freq': 1.5},
            'gyro_x':{'mean': 0.0,  'std': 0.1, 'freq': 1.5},
            'gyro_y':{'mean': 0.0,  'std': 0.1, 'freq': 1.5},
            'gyro_z':{'mean': 0.0,  'std': 0.1, 'freq': 1.2},
        },
        'playing': {
            'acc_x': {'mean': 2.0,  'std': 3.5, 'freq': 2.0},
            'acc_y': {'mean': 1.8,  'std': 3.0, 'freq': 2.5},
            'acc_z': {'mean': 10.0, 'std': 3.5, 'freq': 2.0},
            'gyro_x':{'mean': 1.5,  'std': 2.5, 'freq': 3.0},
            'gyro_y':{'mean': 1.2,  'std': 2.0, 'freq': 3.0},
            'gyro_z':{'mean': 0.8,  'std': 1.5, 'freq': 2.5},
        },
    }

    pattern = activity_patterns.get(
        activity_name.lower(),
        activity_patterns['sitting']   # default
    )

    # Generate time series at 50 Hz
    t    = np.linspace(0, n_samples * 0.02, n_samples)
    data = {}

    for sensor, params in pattern.items():
        base     = params['mean'] + np.random.normal(0, params['std'], n_samples)
        periodic = params['std'] * 0.5 * np.sin(2 * np.pi * params['freq'] * t)
        data[sensor] = base + periodic

    df             = pd.DataFrame(data)
    df['activity'] = activity_name
    df['timestamp']= t
    return df


def generate_complete_dataset(activities,
                               samples_per_activity=2000,
                               output_file='har_dataset.csv'):
    """
    Generate a complete HAR dataset with multiple activities.
    """
    print("=" * 55)
    print("  Generating Sample HAR Dataset")
    print("=" * 55)
    print(f"  Activities          : {activities}")
    print(f"  Samples/activity    : {samples_per_activity}")

    all_data = []
    for i, activity in enumerate(activities):
        print(f"  [{i+1:02d}/{len(activities)}] Generating {activity}...")
        all_data.append(
            generate_activity_data(activity,
                                   n_samples=samples_per_activity,
                                   seed=i * 42)
        )

    dataset = pd.concat(all_data, ignore_index=True)
    dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

    # Reorder columns
    cols    = ['timestamp', 'activity',
               'acc_x', 'acc_y', 'acc_z',
               'gyro_x', 'gyro_y', 'gyro_z']
    dataset = dataset[cols]

    dataset.to_csv(output_file, index=False)

    print(f"\n✅ Dataset saved to: {output_file}")
    print(f"   Total samples      : {len(dataset):,}")
    print(f"\nActivity distribution:")
    print(dataset['activity'].value_counts().sort_index().to_string())
    return dataset


if __name__ == '__main__':
    # All 16 activities — WISDM-51 originals + new ones
    activities = [
        # WISDM-51 originals
        'walking', 'jogging', 'sitting', 'standing',
        'dancing', 'singing',
        # New activities
        'eating', 'drinking', 'playing', 'sleeping', 'typing',
    ]

    dataset = generate_complete_dataset(
        activities,
        samples_per_activity=2000,
        output_file='har_dataset.csv'
    )

    print("\n" + "=" * 55)
    print("Sample rows:")
    print("=" * 55)
    print(dataset.head(5).to_string())

    print("\n" + "=" * 55)
    print("Statistics:")
    print("=" * 55)
    print(dataset.describe().to_string())

    print("\n▶  Next step: python train.py")