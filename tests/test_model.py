"""
Test Isolation Forest detector (Phase 14).

Covers:
 - Untrained detector behavior
 - Training and prediction
 - Model save/load roundtrip
 - Anomaly detection for known fault patterns
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml.detector.isolation_forest import IsolationForestDetector
from ml.data.synthetic import generate_normal, FEATURE_COLUMNS


class TestDetectorUntrained(unittest.TestCase):
    """Tests for the detector before training."""

    def setUp(self) -> None:
        self.detector = IsolationForestDetector(feature_names=FEATURE_COLUMNS)

    def test_is_not_trained(self) -> None:
        self.assertFalse(self.detector._is_trained)

    def test_predict_before_training_returns_safe(self) -> None:
        """Untrained detector should return is_anomaly=False (safe default)."""
        is_anomaly, score, flagged = self.detector.predict_single([28.5, 22.0, 0.05, -85.0])
        self.assertFalse(is_anomaly)


class TestDetectorTraining(unittest.TestCase):
    """Tests for training and prediction after training."""

    def setUp(self) -> None:
        self.detector = IsolationForestDetector(feature_names=FEATURE_COLUMNS)
        df = generate_normal(n_samples=500, seed=42)
        X = df[FEATURE_COLUMNS].to_numpy()
        self.detector.fit(X)

    def test_is_trained_after_fit(self) -> None:
        self.assertTrue(self.detector._is_trained)

    def test_normal_reading_not_anomalous(self) -> None:
        is_anomaly, score, flagged = self.detector.predict_single([28.5, 22.0, 0.05, -85.0])
        self.assertFalse(is_anomaly)

    def test_normal_score_positive(self) -> None:
        _, score, _ = self.detector.predict_single([28.5, 22.0, 0.05, -85.0])
        self.assertGreater(score, 0)

    def test_power_fault_detected(self) -> None:
        is_anomaly, score, _ = self.detector.predict_single([22.5, 36.0, 0.05, -85.0])
        self.assertTrue(is_anomaly)

    def test_anomalous_score_negative(self) -> None:
        _, score, _ = self.detector.predict_single([22.5, 36.0, 0.05, -85.0])
        self.assertLess(score, 0)

    def test_predict_returns_three_values(self) -> None:
        result = self.detector.predict_single([28.5, 22.0, 0.05, -85.0])
        self.assertEqual(len(result), 3)

    def test_flagged_channels_is_list(self) -> None:
        _, _, flagged = self.detector.predict_single([28.5, 22.0, 0.05, -85.0])
        self.assertIsInstance(flagged, list)


class TestDetectorSaveLoad(unittest.TestCase):
    """Tests for model persistence roundtrip."""

    def test_save_and_load(self) -> None:
        detector = IsolationForestDetector(feature_names=FEATURE_COLUMNS)
        df = generate_normal(n_samples=200, seed=7)
        X = df[FEATURE_COLUMNS].to_numpy()
        detector.fit(X)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_model.joblib"
            detector.save(path)
            self.assertTrue(path.exists())

            loaded = IsolationForestDetector.load(path)
            self.assertTrue(loaded._is_trained)

            # Same input should produce same result
            test_input = [28.5, 22.0, 0.05, -85.0]
            orig_anomaly, orig_score, _ = detector.predict_single(test_input)
            load_anomaly, load_score, _ = loaded.predict_single(test_input)
            self.assertEqual(orig_anomaly, load_anomaly)
            self.assertAlmostEqual(orig_score, load_score, places=6)


if __name__ == "__main__":
    unittest.main()
