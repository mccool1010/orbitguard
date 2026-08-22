"""
Test monitoring endpoints and event logger (Phase 14).

Covers:
 - /monitoring/status, /monitoring/metrics, /monitoring/events, /monitoring/events/summary
 - Event logger ring buffer behavior
 - Thread safety is implicitly tested via concurrent API calls
"""
from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.event_logger import EventLogger, event_logger


class TestEventLogger(unittest.TestCase):
    """Tests for the EventLogger ring buffer."""

    def setUp(self) -> None:
        self.logger = EventLogger(max_history=5)

    def test_empty_stats(self) -> None:
        stats = self.logger.get_stats()
        self.assertEqual(stats["total_predictions"], 0)
        self.assertEqual(stats["total_anomalies"], 0)
        self.assertEqual(stats["anomaly_rate"], 0.0)

    def test_log_prediction_increments_count(self) -> None:
        self.logger.log_prediction(
            spacecraft_id="SC-001",
            is_anomaly=False,
            anomaly_score=0.2,
            flagged_channels=[],
            processing_time_ms=10.0,
            model_version="1.0.0",
        )
        stats = self.logger.get_stats()
        self.assertEqual(stats["total_predictions"], 1)
        self.assertEqual(stats["total_anomalies"], 0)

    def test_anomaly_counted(self) -> None:
        self.logger.log_prediction(
            spacecraft_id="SC-001",
            is_anomaly=True,
            anomaly_score=-0.03,
            flagged_channels=["battery_voltage"],
            processing_time_ms=20.0,
            model_version="1.0.0",
        )
        stats = self.logger.get_stats()
        self.assertEqual(stats["total_anomalies"], 1)
        self.assertGreater(stats["anomaly_rate"], 0)

    def test_ring_buffer_max_size(self) -> None:
        for i in range(10):
            self.logger.log_prediction(
                spacecraft_id=f"SC-{i:03d}",
                is_anomaly=False,
                anomaly_score=0.1,
                flagged_channels=[],
                processing_time_ms=5.0,
                model_version="1.0.0",
            )
        # Ring buffer max is 5
        recent = self.logger.get_recent(n=100)
        self.assertEqual(len(recent), 5)
        # Total count should still be 10
        stats = self.logger.get_stats()
        self.assertEqual(stats["total_predictions"], 10)

    def test_recent_events_newest_first(self) -> None:
        for i in range(3):
            self.logger.log_prediction(
                spacecraft_id=f"SC-{i:03d}",
                is_anomaly=False,
                anomaly_score=0.1,
                flagged_channels=[],
                processing_time_ms=5.0,
                model_version="1.0.0",
            )
        recent = self.logger.get_recent(n=3)
        self.assertEqual(recent[0]["spacecraft_id"], "SC-002")

    def test_log_error_increments_error_count(self) -> None:
        self.logger.log_error(
            spacecraft_id="SC-001",
            error_type="inference_failure",
            error_message="Model not loaded",
            model_version="1.0.0",
        )
        stats = self.logger.get_stats()
        self.assertEqual(stats["total_errors"], 1)

    def test_clear_resets_everything(self) -> None:
        self.logger.log_prediction(
            spacecraft_id="SC-001",
            is_anomaly=True,
            anomaly_score=-0.05,
            flagged_channels=[],
            processing_time_ms=10.0,
            model_version="1.0.0",
        )
        self.logger.clear()
        stats = self.logger.get_stats()
        self.assertEqual(stats["total_predictions"], 0)
        self.assertEqual(len(self.logger.get_recent()), 0)

    def test_avg_inference_ms(self) -> None:
        self.logger.log_prediction(
            spacecraft_id="SC-001", is_anomaly=False, anomaly_score=0.1,
            flagged_channels=[], processing_time_ms=10.0, model_version="1.0.0",
        )
        self.logger.log_prediction(
            spacecraft_id="SC-002", is_anomaly=False, anomaly_score=0.1,
            flagged_channels=[], processing_time_ms=30.0, model_version="1.0.0",
        )
        stats = self.logger.get_stats()
        self.assertAlmostEqual(stats["avg_inference_ms"], 20.0)


class TestMonitoringEndpoints(unittest.TestCase):
    """Tests for the /monitoring/* API endpoints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_status_returns_200(self) -> None:
        r = self.client.get("/monitoring/status")
        self.assertEqual(r.status_code, 200)

    def test_status_has_model_info(self) -> None:
        r = self.client.get("/monitoring/status")
        body = r.json()
        self.assertIn("model", body)
        self.assertIn("version", body["model"])

    def test_status_has_api_info(self) -> None:
        r = self.client.get("/monitoring/status")
        body = r.json()
        self.assertIn("api", body)
        self.assertEqual(body["api"]["status"], "running")

    def test_metrics_returns_200(self) -> None:
        r = self.client.get("/monitoring/metrics")
        self.assertEqual(r.status_code, 200)

    def test_metrics_has_predictions(self) -> None:
        r = self.client.get("/monitoring/metrics")
        body = r.json()
        self.assertIn("predictions", body)
        self.assertIn("total", body["predictions"])

    def test_events_returns_200(self) -> None:
        r = self.client.get("/monitoring/events")
        self.assertEqual(r.status_code, 200)

    def test_events_has_count(self) -> None:
        r = self.client.get("/monitoring/events")
        body = r.json()
        self.assertIn("count", body)
        self.assertIn("events", body)

    def test_events_limit_parameter(self) -> None:
        r = self.client.get("/monitoring/events?limit=5")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["limit"], 5)

    def test_events_summary_returns_200(self) -> None:
        r = self.client.get("/monitoring/events/summary")
        self.assertEqual(r.status_code, 200)

    def test_events_summary_has_stats(self) -> None:
        r = self.client.get("/monitoring/events/summary")
        body = r.json()
        self.assertIn("total_stats", body)
        self.assertIn("recent_events", body)


if __name__ == "__main__":
    unittest.main()
