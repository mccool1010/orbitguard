"""
Quick smoke-test: train the detector on synthetic data and run a prediction.

Run from the project root:
    python -m ml.scripts.train_and_test
"""
import sys
from pathlib import Path

# Ensure the project root is on sys.path so this script works when invoked
# directly (`python ml/scripts/train_and_test.py`) as well as via `-m`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from ml.data.synthetic import generate_anomalies, generate_normal
from ml.detector.isolation_forest import IsolationForestDetector

FEATURE_COLUMNS = [
    "battery_voltage",
    "temperature_c",
    "attitude_error_deg",
    "signal_strength_dbm",
]


def main() -> None:
    # --- Training ---
    df_normal = generate_normal(n_samples=1000)
    X_train = df_normal[FEATURE_COLUMNS].to_numpy()

    detector = IsolationForestDetector(feature_names=FEATURE_COLUMNS)
    detector.fit(X_train)

    # --- Evaluate on normal samples ---
    df_test_normal = generate_normal(n_samples=200, seed=1)
    normal_anomalies = sum(
        detector.predict_single(row)[0]
        for row in df_test_normal[FEATURE_COLUMNS].to_numpy()
    )
    print(f"Normal samples flagged (expect ~5%): {normal_anomalies}/200")

    # --- Evaluate on injected anomalies ---
    df_test_anom = generate_anomalies(n_samples=50)
    detected = sum(
        detector.predict_single(row)[0]
        for row in df_test_anom[FEATURE_COLUMNS].to_numpy()
    )
    print(f"Injected anomalies detected: {detected}/50")


if __name__ == "__main__":
    main()
