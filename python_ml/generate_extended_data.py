"""
Generate Extended HAR Dataset — 16 Activities
Run this if you don't have the WISDM-51 Kaggle CSV.
Usage: python generate_extended_data.py
Output: data/extended_har_dataset.csv  (32,000 samples)
"""

import numpy as np
import pandas as pd
import os


def generate_activity(name: str, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    np.random.seed(seed)
    t = np.linspace(0, n * 0.02, n)   # 50 Hz

    # (mean, std, frequency) per axis per activity
    profiles = {
        # ── WISDM-51 original activities ─────────────────────────────────────
        'Walking':   dict(ax=(0.5,1.5,1.5), ay=(0.3,1.0,1.0), az=(9.5,1.5,1.5),
                          gx=(0.3,0.5,1.0), gy=(0.2,0.6,1.0), gz=(0.1,0.4,0.8)),
        'Jogging':   dict(ax=(1.5,3.0,2.5), ay=(1.0,2.5,2.5), az=(9.8,3.0,2.0),
                          gx=(1.0,1.5,3.0), gy=(0.8,1.8,3.0), gz=(0.5,1.2,2.5)),
        'Stairs':    dict(ax=(0.8,2.0,1.0), ay=(0.5,1.5,1.0), az=(9.6,2.0,1.0),
                          gx=(0.5,0.8,1.0), gy=(0.3,1.0,1.0), gz=(0.2,0.6,0.8)),
        'Sitting':   dict(ax=(0.0,0.1,0.1), ay=(0.0,0.1,0.1), az=(9.8,0.2,0.1),
                          gx=(0.0,0.05,0.1),gy=(0.0,0.05,0.1),gz=(0.0,0.05,0.1)),
        'Standing':  dict(ax=(0.1,0.2,0.1), ay=(0.1,0.2,0.1), az=(9.8,0.3,0.1),
                          gx=(0.0,0.1,0.1), gy=(0.0,0.1,0.1), gz=(0.0,0.1,0.1)),
        'Kicking':   dict(ax=(2.0,3.5,0.8), ay=(1.5,3.0,0.8), az=(9.7,3.5,0.8),
                          gx=(1.5,2.5,2.0), gy=(1.0,2.0,2.0), gz=(0.8,1.5,1.5)),
        'catch':     dict(ax=(0.5,1.0,0.5), ay=(1.0,1.5,0.5), az=(9.5,1.5,0.5),
                          gx=(0.3,0.8,0.5), gy=(0.5,1.0,0.5), gz=(0.2,0.6,0.4)),
        'dribbling': dict(ax=(1.0,2.0,2.0), ay=(0.8,1.5,2.0), az=(9.6,2.0,2.0),
                          gx=(0.8,1.2,2.5), gy=(0.6,1.0,2.5), gz=(0.4,0.8,2.0)),
        'shooting':  dict(ax=(1.5,2.5,0.6), ay=(0.5,2.0,0.6), az=(9.7,2.5,0.6),
                          gx=(1.0,2.0,1.0), gy=(0.8,1.5,1.0), gz=(0.5,1.2,0.8)),
        'clapping':  dict(ax=(0.5,1.0,3.0), ay=(1.0,1.5,3.0), az=(9.8,1.0,3.0),
                          gx=(0.5,1.0,3.0), gy=(0.5,1.0,3.0), gz=(0.3,0.8,2.5)),
        'jumping':   dict(ax=(1.0,2.5,1.0), ay=(0.8,2.0,1.0), az=(10.5,4.0,1.0),
                          gx=(0.8,1.5,1.5), gy=(0.6,1.2,1.5), gz=(0.4,1.0,1.2)),
        # ── NEW activities ────────────────────────────────────────────────────
        'Eating':    dict(ax=(0.5,0.4,0.5), ay=(-0.2,0.5,0.3), az=(9.8,0.5,0.2),
                          gx=(0.1,0.2,0.4), gy=(0.0,0.3,0.3),  gz=(0.0,0.2,0.2)),
        'Drinking':  dict(ax=(0.3,0.5,0.6), ay=(0.5,0.6,0.4),  az=(9.5,0.7,0.3),
                          gx=(0.2,0.4,0.5), gy=(0.1,0.5,0.4),  gz=(0.0,0.3,0.3)),
        'Playing':   dict(ax=(2.0,3.5,2.0), ay=(1.8,3.0,2.5),  az=(10.0,3.5,2.0),
                          gx=(1.5,2.5,3.0), gy=(1.2,2.0,3.0),  gz=(0.8,1.5,2.5)),
        'Sleeping':  dict(ax=(0.0,0.05,0.05),ay=(0.0,0.05,0.05),az=(9.8,0.1,0.05),
                          gx=(0.0,0.02,0.05),gy=(0.0,0.02,0.05),gz=(0.0,0.02,0.05)),
        'Typing':    dict(ax=(0.1,0.3,1.5), ay=(0.1,0.2,1.5),  az=(9.8,0.3,1.5),
                          gx=(0.0,0.1,1.5), gy=(0.0,0.1,1.5),  gz=(0.0,0.1,1.2)),
    }

    p = profiles.get(name, profiles['Walking'])

    def sig(mean, std, freq):
        return (mean
                + np.random.normal(0, std, n)
                + std * 0.5 * np.sin(2 * np.pi * freq * t))

    return pd.DataFrame({
        'timestamp': t,
        'activity':  name,
        'acc_x':     sig(*p['ax']),
        'acc_y':     sig(*p['ay']),
        'acc_z':     sig(*p['az']),
        'gyro_x':    sig(*p['gx']),
        'gyro_y':    sig(*p['gy']),
        'gyro_z':    sig(*p['gz']),
    })


def main():
    activities = [
        # WISDM-51 original (11)
        'Walking', 'Jogging', 'Stairs', 'Sitting', 'Standing',
        'Kicking', 'catch', 'dribbling', 'shooting', 'clapping', 'jumping',
        # New activities (5)
        'Eating', 'Drinking', 'Playing', 'Sleeping', 'Typing',
    ]

    print("=" * 55)
    print("  Generating Extended HAR Dataset — 16 activities")
    print("=" * 55)

    frames = []
    for i, act in enumerate(activities):
        print(f"  [{i+1:02d}/{len(activities)}] Generating {act}...")
        frames.append(generate_activity(act, n=2000, seed=i * 42))

    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs('data', exist_ok=True)
    out = os.path.join('data', 'extended_har_dataset.csv')
    df.to_csv(out, index=False)

    print(f"\n✅ Saved → {out}")
    print(f"   Total samples : {len(df):,}")
    print(f"   Activities    : {df['activity'].nunique()}")
    print(f"\nDistribution:")
    print(df['activity'].value_counts().to_string())
    print("\n▶  Next step: python train.py")


if __name__ == '__main__':
    main()