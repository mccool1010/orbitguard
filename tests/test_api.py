"""
End-to-end API tests for OrbitGuard.

These tests exercise the full request path:
    HTTP POST → FastAPI router → AnomalyService → IsolationForest
    → EvidenceBuilder → MockLLMService → AnomalyResult → HTTP response

The detector is trained automatically by the FastAPI lifespan hook in
backend/app/main.py when TestClient enters its context.  No manual fit()
is performed here; that was the workaround for the original bug where the
live API always returned is_anomaly=False because the detector was never
trained at startup.

Run from the project root:
    python -m unittest tests.test_api -v
    python tests/test_api.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from backend.app.main import app

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

NORMAL_READING = {
    "spacecraft_id": "SC-001",
    "timestamp":     "2025-01-15T10:30:00Z",
    "battery_voltage":     28.5,   # exact baseline mean
    "temperature_c":       22.0,
    "attitude_error_deg":  0.05,
    "signal_strength_dbm": -85.0,
}

# Severe power fault: battery at 21.5 V (z ~ -23), temperature at 38 °C (z ~ +8).
# Both channels are far enough from the training distribution that the
# Isolation Forest reliably flags this reading after training on normal data.
ANOMALOUS_READING = {
    "spacecraft_id": "SC-001",
    "timestamp":     "2025-01-15T10:31:00Z",
    "battery_voltage":     21.5,
    "temperature_c":       38.0,
    "attitude_error_deg":  0.05,
    "signal_strength_dbm": -85.0,
}


# Power-fault reading reported as triggering the bug:
# battery 22.5 V (z = (22.5-28.5)/0.3 = -20), temperature 36 °C (z = +7).
# After the lifespan fix the detector is trained on startup, so both these
# channels are far enough outside the normal envelope to be flagged reliably.
REPORTED_FAULT_READING = {
    "spacecraft_id": "SC-REGRESSION",
    "timestamp":     "2025-06-01T00:00:00Z",
    "battery_voltage":     22.5,
    "temperature_c":       36.0,
    "attitude_error_deg":  0.05,
    "signal_strength_dbm": -85.0,
}

# ---------------------------------------------------------------------------
# Fault-scenario fixtures used by TestFlaggedChannelsConsistency
# Each reading is taken from the severe tier of ml/data/synthetic.py so the
# expected significant_signals are well-defined and stable across runs.
# ---------------------------------------------------------------------------

POWER_FAULT_READING = {
    "spacecraft_id": "SC-POWER",
    "timestamp": "2025-06-01T01:00:00Z",
    "battery_voltage":     22.5,   # z = -20.0
    "temperature_c":       36.0,   # z = +7.0
    "attitude_error_deg":  0.05,   # z =  0.0  (nominal)
    "signal_strength_dbm": -85.0,  # z =  0.0  (nominal)
}

THERMAL_FAULT_READING = {
    "spacecraft_id": "SC-THERMAL",
    "timestamp": "2025-06-01T02:00:00Z",
    "battery_voltage":     28.5,   # z =  0.0  (nominal)
    "temperature_c":       -12.0,  # z = -17.0
    "attitude_error_deg":  0.25,   # z = +10.0
    "signal_strength_dbm": -85.0,  # z =  0.0  (nominal)
}

COMM_FAULT_READING = {
    "spacecraft_id": "SC-COMM",
    "timestamp": "2025-06-01T03:00:00Z",
    "battery_voltage":     28.5,   # z =  0.0  (nominal)
    "temperature_c":       22.0,   # z =  0.0  (nominal)
    "attitude_error_deg":  0.30,   # z = +12.5
    "signal_strength_dbm": -110.0, # z =  -8.3
}

RADIATION_FAULT_READING = {
    "spacecraft_id": "SC-RADIATION",
    "timestamp": "2025-06-01T04:00:00Z",
    "battery_voltage":     26.8,   # z =  -5.7
    "temperature_c":       22.0,   # z =  0.0  (nominal)
    "attitude_error_deg":  3.5,    # z = +172.5
    "signal_strength_dbm": -92.0,  # z =  -2.3
}


class TestOrbitGuardAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        """
        Enter the TestClient context manager, which fires the FastAPI
        lifespan hook (startup → trains the IsolationForest → yield →
        shutdown).  This is identical to what uvicorn does on server start.

        Using TestClient as a context manager is required; simply calling
        TestClient(app) does NOT trigger the lifespan.
        """
        cls._client_ctx = TestClient(app)
        cls._client_ctx.__enter__()
        cls.client = cls._client_ctx

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_ctx.__exit__(None, None, None)

    # ------------------------------------------------------------------
    # /health
    # ------------------------------------------------------------------

    def test_health_returns_200(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)

    def test_health_body(self) -> None:
        r = self.client.get("/health")
        body = r.json()
        self.assertEqual(body["status"], "ok")

    # ------------------------------------------------------------------
    # POST /telemetry/analyze — normal reading
    # ------------------------------------------------------------------

    def test_normal_reading_returns_200(self) -> None:
        r = self.client.post("/telemetry/analyze", json=NORMAL_READING)
        self.assertEqual(r.status_code, 200)

    def test_normal_reading_is_not_anomaly(self) -> None:
        r = self.client.post("/telemetry/analyze", json=NORMAL_READING)
        self.assertFalse(r.json()["is_anomaly"])

    def test_normal_reading_score_positive(self) -> None:
        # IsolationForest decision_function > 0 for inliers
        r = self.client.post("/telemetry/analyze", json=NORMAL_READING)
        self.assertGreater(r.json()["anomaly_score"], 0.0)

    def test_normal_reading_no_evidence(self) -> None:
        r = self.client.post("/telemetry/analyze", json=NORMAL_READING)
        self.assertIsNone(r.json()["evidence"])

    def test_normal_reading_no_explanation(self) -> None:
        r = self.client.post("/telemetry/analyze", json=NORMAL_READING)
        self.assertIsNone(r.json()["explanation"])

    def test_normal_reading_spacecraft_id_echoed(self) -> None:
        r = self.client.post("/telemetry/analyze", json=NORMAL_READING)
        self.assertEqual(r.json()["spacecraft_id"], "SC-001")

    def test_normal_reading_timestamp_echoed(self) -> None:
        r = self.client.post("/telemetry/analyze", json=NORMAL_READING)
        # FastAPI serialises datetime; check the date portion is present
        self.assertIn("2025-01-15", r.json()["timestamp"])

    # ------------------------------------------------------------------
    # POST /telemetry/analyze — anomalous reading
    # ------------------------------------------------------------------

    def test_anomalous_reading_returns_200(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertEqual(r.status_code, 200)

    def test_anomalous_reading_is_anomaly(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertTrue(r.json()["is_anomaly"])

    def test_anomalous_reading_score_negative(self) -> None:
        # IsolationForest decision_function < 0 for anomalies
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertLess(r.json()["anomaly_score"], 0.0)

    # Evidence ----

    def test_anomalous_reading_has_evidence(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertIsNotNone(r.json()["evidence"])

    def test_evidence_has_four_channels(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertEqual(len(r.json()["evidence"]["channels"]), 4)

    def test_evidence_channels_sorted_by_z_descending(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        z_scores = [abs(ch["z_score"]) for ch in r.json()["evidence"]["channels"]]
        self.assertEqual(z_scores, sorted(z_scores, reverse=True))

    def test_evidence_significant_signals_nonempty(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertGreater(len(r.json()["evidence"]["significant_signals"]), 0)

    def test_evidence_battery_voltage_is_significant(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertIn("battery_voltage", r.json()["evidence"]["significant_signals"])

    def test_evidence_temperature_is_significant(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertIn("temperature_c", r.json()["evidence"]["significant_signals"])

    def test_evidence_channel_fields_present(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        ch = r.json()["evidence"]["channels"][0]
        for field in ("channel", "value", "baseline", "std", "unit", "delta", "z_score", "significant"):
            self.assertIn(field, ch)

    def test_evidence_battery_voltage_value_correct(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        channels = {ch["channel"]: ch for ch in r.json()["evidence"]["channels"]}
        self.assertAlmostEqual(channels["battery_voltage"]["value"], 21.5, places=3)

    # Explanation ----

    def test_anomalous_reading_has_explanation(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertIsNotNone(r.json()["explanation"])

    def test_explanation_fields_present(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        expl = r.json()["explanation"]
        for field in ("affected_subsystem", "summary", "severity", "confidence", "recommended_actions"):
            self.assertIn(field, expl)

    def test_explanation_routes_to_power_system(self) -> None:
        # Dominant channel is battery_voltage → MockLLMService maps to "Power System"
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        self.assertIn("Power", r.json()["explanation"]["affected_subsystem"])

    def test_explanation_severity_is_valid(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        from backend.app.services.llm_service import AnomalyExplanation
        self.assertIn(r.json()["explanation"]["severity"], AnomalyExplanation.SEVERITY_LEVELS)

    def test_explanation_confidence_is_valid(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        from backend.app.services.llm_service import AnomalyExplanation
        self.assertIn(r.json()["explanation"]["confidence"], AnomalyExplanation.CONFIDENCE_LEVELS)

    def test_explanation_has_recommended_actions(self) -> None:
        r = self.client.post("/telemetry/analyze", json=ANOMALOUS_READING)
        actions = r.json()["explanation"]["recommended_actions"]
        self.assertIsInstance(actions, list)
        self.assertGreater(len(actions), 0)

    # ------------------------------------------------------------------
    # POST /telemetry/analyze — input validation
    # ------------------------------------------------------------------

    def test_missing_field_returns_422(self) -> None:
        bad = {k: v for k, v in NORMAL_READING.items() if k != "battery_voltage"}
        r = self.client.post("/telemetry/analyze", json=bad)
        self.assertEqual(r.status_code, 422)

    def test_wrong_type_returns_422(self) -> None:
        bad = {**NORMAL_READING, "battery_voltage": "not-a-number"}
        r = self.client.post("/telemetry/analyze", json=bad)
        self.assertEqual(r.status_code, 422)

    def test_empty_body_returns_422(self) -> None:
        r = self.client.post("/telemetry/analyze", json={})
        self.assertEqual(r.status_code, 422)


    # ------------------------------------------------------------------
    # Regression: live API must flag obvious power faults
    #
    # Bug: before the lifespan fix, the detector was never trained at
    # startup.  predict_single() returned (False, 0.0, []) for every
    # input because _is_trained was False.  The live API therefore
    # returned is_anomaly=False even for battery=22.5 V (z=-20) and
    # temperature=36 °C (z=+7) — a clear power-system fault.
    # ------------------------------------------------------------------

    def test_regression_reported_power_fault_is_anomaly(self) -> None:
        """Reported bug: battery 22.5 V + temp 36 °C must be flagged."""
        r = self.client.post("/telemetry/analyze", json=REPORTED_FAULT_READING)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(
            r.json()["is_anomaly"],
            "battery=22.5V (z=-20) + temp=36°C (z=+7) must be anomalous "
            "after the detector is trained on startup.",
        )

    def test_regression_reported_fault_has_evidence(self) -> None:
        """Anomaly evidence must be populated for the reported fault."""
        r = self.client.post("/telemetry/analyze", json=REPORTED_FAULT_READING)
        self.assertIsNotNone(r.json()["evidence"])

    def test_regression_reported_fault_has_explanation(self) -> None:
        """MockLLM explanation must be populated for the reported fault."""
        r = self.client.post("/telemetry/analyze", json=REPORTED_FAULT_READING)
        self.assertIsNotNone(r.json()["explanation"])

    def test_regression_reported_fault_routes_to_power_system(self) -> None:
        """battery_voltage dominates → MockLLMService must route to Power System."""
        r = self.client.post("/telemetry/analyze", json=REPORTED_FAULT_READING)
        self.assertIn("Power", r.json()["explanation"]["affected_subsystem"])

    def test_regression_detector_trained_at_startup(self) -> None:
        """
        Directly verify that the detector the service holds is trained —
        i.e. that the lifespan hook ran before requests were served.
        """
        from backend.app.routers.telemetry import _service
        self.assertTrue(
            _service._detector._is_trained,
            "Detector must be trained by the lifespan hook before any request.",
        )


# ---------------------------------------------------------------------------
# Regression: flagged_channels must match evidence.significant_signals
#
# Before the fix, flagged_channels was populated from _flag_channels() on the
# Isolation Forest — a model-global heuristic based on feature_importances_
# that returns the same channel(s) for every reading regardless of the actual
# sensor values.  The fix derives flagged_channels from evidence.significant_
# signals instead, so all three fields (flagged_channels, evidence.significant_
# signals, and the LLM explanation subsystem) agree on which channels deviated.
# ---------------------------------------------------------------------------

class TestFlaggedChannelsConsistency(unittest.TestCase):
    """
    Verify that flagged_channels == evidence.significant_signals for each
    severe fault scenario, and that both are empty for a normal reading.
    """

    @classmethod
    def setUpClass(cls) -> None:
        # Reuse the same context-manager pattern so the lifespan fires once.
        cls._client_ctx = TestClient(app)
        cls._client_ctx.__enter__()
        cls.client = cls._client_ctx

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_ctx.__exit__(None, None, None)

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _post(self, payload: dict) -> dict:
        r = self.client.post("/telemetry/analyze", json=payload)
        self.assertEqual(r.status_code, 200)
        return r.json()

    def _assert_consistency(self, body: dict) -> None:
        """flagged_channels and evidence.significant_signals must be equal."""
        flagged = body["flagged_channels"]
        sig     = body["evidence"]["significant_signals"]
        self.assertEqual(
            flagged, sig,
            f"flagged_channels {flagged} != evidence.significant_signals {sig}",
        )

    # ------------------------------------------------------------------
    # Normal reading: everything empty / None
    # ------------------------------------------------------------------

    def test_normal_flagged_channels_empty(self) -> None:
        body = self._post(NORMAL_READING)
        self.assertFalse(body["is_anomaly"])
        self.assertEqual(body["flagged_channels"], [])

    def test_normal_evidence_is_none(self) -> None:
        body = self._post(NORMAL_READING)
        self.assertIsNone(body["evidence"])

    # ------------------------------------------------------------------
    # Power fault: battery_voltage + temperature_c
    # ------------------------------------------------------------------

    def test_power_fault_is_anomaly(self) -> None:
        body = self._post(POWER_FAULT_READING)
        self.assertTrue(body["is_anomaly"])

    def test_power_fault_flagged_channels_consistent(self) -> None:
        body = self._post(POWER_FAULT_READING)
        self._assert_consistency(body)

    def test_power_fault_flags_battery_voltage(self) -> None:
        body = self._post(POWER_FAULT_READING)
        self.assertIn("battery_voltage", body["flagged_channels"])

    def test_power_fault_flags_temperature(self) -> None:
        body = self._post(POWER_FAULT_READING)
        self.assertIn("temperature_c", body["flagged_channels"])

    def test_power_fault_does_not_flag_attitude(self) -> None:
        body = self._post(POWER_FAULT_READING)
        self.assertNotIn("attitude_error_deg", body["flagged_channels"])

    def test_power_fault_does_not_flag_signal(self) -> None:
        body = self._post(POWER_FAULT_READING)
        self.assertNotIn("signal_strength_dbm", body["flagged_channels"])

    # ------------------------------------------------------------------
    # Thermal fault: temperature_c + attitude_error_deg
    # ------------------------------------------------------------------

    def test_thermal_fault_is_anomaly(self) -> None:
        body = self._post(THERMAL_FAULT_READING)
        self.assertTrue(body["is_anomaly"])

    def test_thermal_fault_flagged_channels_consistent(self) -> None:
        body = self._post(THERMAL_FAULT_READING)
        self._assert_consistency(body)

    def test_thermal_fault_flags_temperature(self) -> None:
        body = self._post(THERMAL_FAULT_READING)
        self.assertIn("temperature_c", body["flagged_channels"])

    def test_thermal_fault_flags_attitude(self) -> None:
        body = self._post(THERMAL_FAULT_READING)
        self.assertIn("attitude_error_deg", body["flagged_channels"])

    def test_thermal_fault_does_not_flag_battery(self) -> None:
        body = self._post(THERMAL_FAULT_READING)
        self.assertNotIn("battery_voltage", body["flagged_channels"])

    def test_thermal_fault_does_not_flag_signal(self) -> None:
        body = self._post(THERMAL_FAULT_READING)
        self.assertNotIn("signal_strength_dbm", body["flagged_channels"])

    # ------------------------------------------------------------------
    # Communications fault: signal_strength_dbm + attitude_error_deg
    # ------------------------------------------------------------------

    def test_comm_fault_is_anomaly(self) -> None:
        body = self._post(COMM_FAULT_READING)
        self.assertTrue(body["is_anomaly"])

    def test_comm_fault_flagged_channels_consistent(self) -> None:
        body = self._post(COMM_FAULT_READING)
        self._assert_consistency(body)

    def test_comm_fault_flags_signal(self) -> None:
        body = self._post(COMM_FAULT_READING)
        self.assertIn("signal_strength_dbm", body["flagged_channels"])

    def test_comm_fault_flags_attitude(self) -> None:
        body = self._post(COMM_FAULT_READING)
        self.assertIn("attitude_error_deg", body["flagged_channels"])

    def test_comm_fault_does_not_flag_battery(self) -> None:
        body = self._post(COMM_FAULT_READING)
        self.assertNotIn("battery_voltage", body["flagged_channels"])

    def test_comm_fault_does_not_flag_temperature(self) -> None:
        body = self._post(COMM_FAULT_READING)
        self.assertNotIn("temperature_c", body["flagged_channels"])

    # ------------------------------------------------------------------
    # Radiation fault: attitude_error_deg + battery_voltage + signal_strength_dbm
    # ------------------------------------------------------------------

    def test_radiation_fault_is_anomaly(self) -> None:
        body = self._post(RADIATION_FAULT_READING)
        self.assertTrue(body["is_anomaly"])

    def test_radiation_fault_flagged_channels_consistent(self) -> None:
        body = self._post(RADIATION_FAULT_READING)
        self._assert_consistency(body)

    def test_radiation_fault_flags_attitude(self) -> None:
        body = self._post(RADIATION_FAULT_READING)
        self.assertIn("attitude_error_deg", body["flagged_channels"])

    def test_radiation_fault_flags_battery(self) -> None:
        body = self._post(RADIATION_FAULT_READING)
        self.assertIn("battery_voltage", body["flagged_channels"])

    def test_radiation_fault_flags_signal(self) -> None:
        body = self._post(RADIATION_FAULT_READING)
        self.assertIn("signal_strength_dbm", body["flagged_channels"])

    def test_radiation_fault_does_not_flag_temperature(self) -> None:
        body = self._post(RADIATION_FAULT_READING)
        self.assertNotIn("temperature_c", body["flagged_channels"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
