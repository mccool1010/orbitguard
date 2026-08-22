"""
Test error handling and graceful failure paths (Phase 14).

Covers:
 - Malformed JSON
 - Wrong types
 - Validation error response format
 - Enhanced health check fields
 - New enrichment fields in response
"""
from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from backend.app.main import app


class TestValidationErrorResponses(unittest.TestCase):
    """Tests that validation errors return structured responses."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_empty_body_returns_422(self) -> None:
        r = self.client.post("/telemetry/analyze", json={})
        self.assertEqual(r.status_code, 422)

    def test_missing_field_returns_422(self) -> None:
        r = self.client.post("/telemetry/analyze", json={
            "spacecraft_id": "SC-001",
            "timestamp": "2025-01-15T10:30:00Z",
            # missing battery_voltage, temperature_c, etc.
        })
        self.assertEqual(r.status_code, 422)

    def test_wrong_type_returns_422(self) -> None:
        r = self.client.post("/telemetry/analyze", json={
            "spacecraft_id": "SC-001",
            "timestamp": "2025-01-15T10:30:00Z",
            "battery_voltage": "not_a_number",
            "temperature_c": 22.0,
            "attitude_error_deg": 0.05,
            "signal_strength_dbm": -85.0,
        })
        self.assertEqual(r.status_code, 422)

    def test_out_of_range_battery_returns_422(self) -> None:
        r = self.client.post("/telemetry/analyze", json={
            "spacecraft_id": "SC-001",
            "timestamp": "2025-01-15T10:30:00Z",
            "battery_voltage": 999.0,
            "temperature_c": 22.0,
            "attitude_error_deg": 0.05,
            "signal_strength_dbm": -85.0,
        })
        self.assertEqual(r.status_code, 422)

    def test_empty_spacecraft_id_returns_422(self) -> None:
        r = self.client.post("/telemetry/analyze", json={
            "spacecraft_id": "",
            "timestamp": "2025-01-15T10:30:00Z",
            "battery_voltage": 28.5,
            "temperature_c": 22.0,
            "attitude_error_deg": 0.05,
            "signal_strength_dbm": -85.0,
        })
        self.assertEqual(r.status_code, 422)

    def test_positive_signal_strength_returns_422(self) -> None:
        r = self.client.post("/telemetry/analyze", json={
            "spacecraft_id": "SC-001",
            "timestamp": "2025-01-15T10:30:00Z",
            "battery_voltage": 28.5,
            "temperature_c": 22.0,
            "attitude_error_deg": 0.05,
            "signal_strength_dbm": 10.0,
        })
        self.assertEqual(r.status_code, 422)


class TestEnhancedHealthCheck(unittest.TestCase):
    """Tests for the enhanced /health endpoint."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_has_status(self) -> None:
        r = self.client.get("/health")
        body = r.json()
        self.assertIn("status", body)

    def test_health_has_model_field(self) -> None:
        r = self.client.get("/health")
        body = r.json()
        self.assertIn("model", body)

    def test_health_has_version(self) -> None:
        r = self.client.get("/health")
        body = r.json()
        self.assertIn("version", body)
        self.assertIsInstance(body["version"], str)

    def test_health_has_uptime(self) -> None:
        r = self.client.get("/health")
        body = r.json()
        self.assertIn("uptime_seconds", body)
        self.assertGreaterEqual(body["uptime_seconds"], 0)

    def test_health_has_total_predictions(self) -> None:
        r = self.client.get("/health")
        body = r.json()
        self.assertIn("total_predictions", body)
        self.assertIsInstance(body["total_predictions"], int)


class TestEnrichedResponse(unittest.TestCase):
    """Tests that new enrichment fields are present in API responses."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def _analyze_normal(self) -> dict:
        r = self.client.post("/telemetry/analyze", json={
            "spacecraft_id": "SC-001",
            "timestamp": "2025-01-15T10:30:00Z",
            "battery_voltage": 28.5,
            "temperature_c": 22.0,
            "attitude_error_deg": 0.05,
            "signal_strength_dbm": -85.0,
        })
        self.assertEqual(r.status_code, 200)
        return r.json()

    def _analyze_fault(self) -> dict:
        r = self.client.post("/telemetry/analyze", json={
            "spacecraft_id": "SC-001",
            "timestamp": "2025-01-15T10:30:00Z",
            "battery_voltage": 22.5,
            "temperature_c": 36.0,
            "attitude_error_deg": 0.05,
            "signal_strength_dbm": -85.0,
        })
        self.assertEqual(r.status_code, 200)
        return r.json()

    def test_model_version_in_response(self) -> None:
        body = self._analyze_normal()
        self.assertIn("model_version", body)
        self.assertIsNotNone(body["model_version"])

    def test_anomaly_threshold_in_response(self) -> None:
        body = self._analyze_normal()
        self.assertIn("anomaly_threshold", body)

    def test_performance_in_response(self) -> None:
        body = self._analyze_normal()
        self.assertIn("performance", body)
        perf = body["performance"]
        self.assertIn("total_ms", perf)
        self.assertIn("inference_ms", perf)
        self.assertGreater(perf["total_ms"], 0)

    def test_fault_has_performance(self) -> None:
        body = self._analyze_fault()
        self.assertIn("performance", body)
        perf = body["performance"]
        self.assertGreater(perf["total_ms"], 0)

    def test_fault_has_model_version(self) -> None:
        body = self._analyze_fault()
        self.assertIn("model_version", body)
        self.assertEqual(body["model_version"], "1.0.0")


if __name__ == "__main__":
    unittest.main()
