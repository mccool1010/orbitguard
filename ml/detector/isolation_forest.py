"""
IsolationForest-based anomaly detector.

This module wraps scikit-learn's IsolationForest with a clean interface that
the rest of the codebase depends on.  Swap the underlying algorithm here
without touching any other module.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)

# Anomaly score threshold below which a reading is flagged.
# IsolationForest.decision_function returns values roughly in [-0.5, 0.5];
# scores below 0 indicate anomalies.
_ANOMALY_THRESHOLD = 0.0


class IsolationForestDetector:
    """
    Wraps sklearn IsolationForest for spacecraft telemetry anomaly detection.

    Uses a **hybrid approach**: the Isolation Forest captures multivariate
    density-based anomalies, while a per-channel z-score check catches
    single-channel outliers that the IF may miss (since IF evaluates the
    full feature vector, a single extreme channel can be masked by normal
    values in other channels).

    Usage:
        detector = IsolationForestDetector(feature_names=[...])
        detector.fit(X_train)                   # numpy array, shape (n, features)
        is_anomaly, score, flagged = detector.predict_single(x)
    """

    # Z-score threshold for per-channel anomaly flagging
    Z_THRESHOLD = 3.0

    def __init__(
        self,
        feature_names: list[str],
        contamination: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self.feature_names = feature_names
        self._model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
        )
        self._is_trained = False
        # Training distribution statistics (populated by fit())
        self._train_mean: Optional[np.ndarray] = None
        self._train_std: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> None:
        """Train the detector on historical telemetry data."""
        self._model.fit(X)
        # Store training statistics for z-score based channel flagging
        self._train_mean = np.mean(X, axis=0)
        self._train_std = np.std(X, axis=0)
        # Prevent division by zero for any constant features
        self._train_std = np.where(self._train_std < 1e-10, 1e-10, self._train_std)
        self._is_trained = True
        logger.info(
            "IsolationForestDetector trained on %d samples. "
            "Channel means: %s, stds: %s",
            len(X),
            {n: f"{m:.3f}" for n, m in zip(self.feature_names, self._train_mean)},
            {n: f"{s:.3f}" for n, s in zip(self.feature_names, self._train_std)},
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """
        Evaluate a matrix of telemetry readings in one shot.

        Args:
            X: shape (n_samples, n_features)

        Returns:
            Boolean array of shape (n_samples,) — True where anomalous.
        """
        if not self._is_trained:
            logger.warning("Detector not trained; returning all-False array.")
            return np.zeros(len(X), dtype=bool)

        # IF-based detection
        scores = self._model.decision_function(X)
        if_anomalies = scores < _ANOMALY_THRESHOLD

        # Z-score-based detection (any channel |z| > threshold)
        z_scores = np.abs((X - self._train_mean) / self._train_std)
        z_anomalies = np.any(z_scores > self.Z_THRESHOLD, axis=1)

        # Hybrid: flag if EITHER method detects
        return if_anomalies | z_anomalies

    def predict_single(
        self, features: list[float]
    ) -> tuple[bool, float, list[str]]:
        """
        Evaluate one telemetry reading.

        Uses hybrid detection:
        1. Isolation Forest decision_function (multivariate density)
        2. Per-channel z-score check (catches single-channel outliers)

        Returns:
            is_anomaly  – True when the reading is considered anomalous.
            score       – Raw decision-function value (lower = more anomalous).
            flagged     – Feature names whose z-score exceeds the threshold.
        """
        if not self._is_trained:
            logger.warning("Detector not trained; returning default safe result.")
            return False, 0.0, []

        x = np.array(features, dtype=float).reshape(1, -1)

        # Isolation Forest score
        score: float = float(self._model.decision_function(x)[0])
        if_anomaly = score < _ANOMALY_THRESHOLD

        # Per-channel z-scores
        z_scores = np.abs((x[0] - self._train_mean) / self._train_std)
        z_flagged = [
            name for name, z in zip(self.feature_names, z_scores)
            if z > self.Z_THRESHOLD
        ]
        z_anomaly = len(z_flagged) > 0

        # Hybrid decision: either method triggers anomaly
        is_anomaly = if_anomaly or z_anomaly

        # Flagged channels: from z-score analysis (more interpretable)
        flagged = z_flagged if is_anomaly else []

        return is_anomaly, score, flagged

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """Persist the trained model to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: Path) -> "IsolationForestDetector":
        """Load a previously saved detector from disk."""
        detector: IsolationForestDetector = joblib.load(path)
        logger.info("Model loaded from %s", path)
        return detector

