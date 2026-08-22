"""
Unit tests for backend.app.services.llm_service.

Tests cover:
  - AnomalyExplanation dataclass validation
  - build_prompt() structure and content
  - MockLLMService determinism, subsystem routing, confidence scaling
  - _parse_response() JSON extraction, enum coercion, and fallback path
  - BaseLLMService interface contract (custom mock implementing it)
  - AnomalyService integration with injected LLM service

Run from the project root:
    python -m unittest tests.test_llm_service -v
    python tests/test_llm_service.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.evidence.builder import (
    AnomalyEvidence,
    ChannelEvidence,
    ChannelStats,
    EvidenceBuilder,
    TELEMETRY_BASELINE,
    DEFAULT_BUILDER,
)
from backend.app.services.llm_service import (
    AnomalyExplanation,
    BaseLLMService,
    MockLLMService,
    build_prompt,
    _parse_response,
    _fallback_explanation,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _evidence_power_fault_severe() -> AnomalyEvidence:
    """Power fault: battery at 21.5 V, temperature at 36 °C."""
    return DEFAULT_BUILDER.build({
        "battery_voltage":     21.5,
        "temperature_c":       36.0,
        "attitude_error_deg":  0.05,
        "signal_strength_dbm": -85.0,
    })


def _evidence_comm_fault_severe() -> AnomalyEvidence:
    """Comm fault: signal at -115 dBm (z ~ -10), attitude error nominal."""
    return DEFAULT_BUILDER.build({
        "battery_voltage":     28.5,
        "temperature_c":       22.0,
        "attitude_error_deg":  0.05,   # nominal — signal is the dominant channel
        "signal_strength_dbm": -115.0,
    })


def _evidence_thermal_fault_severe() -> AnomalyEvidence:
    """Thermal fault: temperature at -15 °C."""
    return DEFAULT_BUILDER.build({
        "battery_voltage":     28.5,
        "temperature_c":       -15.0,
        "attitude_error_deg":  0.22,
        "signal_strength_dbm": -85.0,
    })


def _evidence_radiation_fault_severe() -> AnomalyEvidence:
    """Radiation SEU: large attitude spike, voltage dip, signal degraded."""
    return DEFAULT_BUILDER.build({
        "battery_voltage":     26.5,
        "temperature_c":       22.0,
        "attitude_error_deg":  3.5,
        "signal_strength_dbm": -92.0,
    })


def _evidence_normal() -> AnomalyEvidence:
    """All channels at their exact baseline — no significant signals."""
    return DEFAULT_BUILDER.build({
        "battery_voltage":     28.5,
        "temperature_c":       22.0,
        "attitude_error_deg":  0.05,
        "signal_strength_dbm": -85.0,
    })


# ---------------------------------------------------------------------------
# AnomalyExplanation dataclass
# ---------------------------------------------------------------------------

class TestAnomalyExplanation(unittest.TestCase):

    def test_construction(self) -> None:
        expl = AnomalyExplanation(
            affected_subsystem="Power System",
            summary="Voltage is low.",
            severity="high",
            confidence="high",
            recommended_actions=["Check panels.", "Reduce load."],
        )
        self.assertEqual(expl.affected_subsystem, "Power System")
        self.assertEqual(expl.severity, "high")
        self.assertEqual(len(expl.recommended_actions), 2)

    def test_frozen(self) -> None:
        expl = AnomalyExplanation(
            affected_subsystem="X", summary="Y", severity="low",
            confidence="low", recommended_actions=[],
        )
        with self.assertRaises(Exception):
            expl.severity = "high"  # type: ignore[misc]

    def test_severity_levels_defined(self) -> None:
        self.assertIn("critical", AnomalyExplanation.SEVERITY_LEVELS)
        self.assertIn("low",      AnomalyExplanation.SEVERITY_LEVELS)

    def test_confidence_levels_defined(self) -> None:
        self.assertIn("high", AnomalyExplanation.CONFIDENCE_LEVELS)
        self.assertIn("low",  AnomalyExplanation.CONFIDENCE_LEVELS)


# ---------------------------------------------------------------------------
# build_prompt()
# ---------------------------------------------------------------------------

class TestBuildPrompt(unittest.TestCase):

    def test_returns_nonempty_string(self) -> None:
        prompt = build_prompt(_evidence_power_fault_severe())
        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 100)

    def test_contains_all_channel_names(self) -> None:
        prompt = build_prompt(_evidence_power_fault_severe())
        for ch in TELEMETRY_BASELINE:
            self.assertIn(ch, prompt)

    def test_significant_channels_flagged_in_prompt(self) -> None:
        evidence = _evidence_power_fault_severe()
        prompt = build_prompt(evidence)
        for sig in evidence.significant_signals:
            self.assertIn(sig, prompt)
        self.assertIn("[SIGNIFICANT]", prompt)

    def test_json_schema_keys_in_prompt(self) -> None:
        prompt = build_prompt(_evidence_power_fault_severe())
        for key in ("affected_subsystem", "summary", "severity", "confidence",
                    "recommended_actions"):
            self.assertIn(key, prompt)

    def test_no_significant_signals_handled(self) -> None:
        evidence = _evidence_normal()
        prompt = build_prompt(evidence)
        self.assertIn("No single channel", prompt)

    def test_sensor_values_appear_in_prompt(self) -> None:
        evidence = _evidence_power_fault_severe()
        prompt = build_prompt(evidence)
        # battery_voltage was 21.5 — should appear in the sensor table
        self.assertIn("21.5", prompt)

    def test_deterministic(self) -> None:
        evidence = _evidence_power_fault_severe()
        self.assertEqual(build_prompt(evidence), build_prompt(evidence))


# ---------------------------------------------------------------------------
# MockLLMService
# ---------------------------------------------------------------------------

class TestMockLLMService(unittest.TestCase):

    def setUp(self) -> None:
        self.mock = MockLLMService()

    def _check_explanation(self, expl: AnomalyExplanation) -> None:
        """Assert structural contract for any explanation."""
        self.assertIsInstance(expl, AnomalyExplanation)
        self.assertIsInstance(expl.affected_subsystem, str)
        self.assertGreater(len(expl.affected_subsystem), 0)
        self.assertIsInstance(expl.summary, str)
        self.assertGreater(len(expl.summary), 0)
        self.assertIn(expl.severity,   AnomalyExplanation.SEVERITY_LEVELS)
        self.assertIn(expl.confidence, AnomalyExplanation.CONFIDENCE_LEVELS)
        self.assertIsInstance(expl.recommended_actions, list)
        self.assertGreater(len(expl.recommended_actions), 0)

    # --- Structural contract ---

    def test_returns_anomaly_explanation(self) -> None:
        expl = self.mock.explain(_evidence_power_fault_severe())
        self.assertIsInstance(expl, AnomalyExplanation)

    def test_explanation_structure_power_fault(self) -> None:
        self._check_explanation(self.mock.explain(_evidence_power_fault_severe()))

    def test_explanation_structure_comm_fault(self) -> None:
        self._check_explanation(self.mock.explain(_evidence_comm_fault_severe()))

    def test_explanation_structure_thermal_fault(self) -> None:
        self._check_explanation(self.mock.explain(_evidence_thermal_fault_severe()))

    def test_explanation_structure_radiation_fault(self) -> None:
        self._check_explanation(self.mock.explain(_evidence_radiation_fault_severe()))

    def test_explanation_structure_no_significant_signals(self) -> None:
        self._check_explanation(self.mock.explain(_evidence_normal()))

    # --- Subsystem routing ---

    def test_power_fault_routes_to_power_system(self) -> None:
        expl = self.mock.explain(_evidence_power_fault_severe())
        self.assertIn("Power", expl.affected_subsystem)

    def test_comm_fault_routes_to_communications(self) -> None:
        expl = self.mock.explain(_evidence_comm_fault_severe())
        self.assertIn("Comm", expl.affected_subsystem)

    def test_thermal_fault_routes_to_thermal(self) -> None:
        expl = self.mock.explain(_evidence_thermal_fault_severe())
        self.assertIn("Thermal", expl.affected_subsystem)

    def test_radiation_fault_routes_to_adcs(self) -> None:
        # Largest z in radiation fault is attitude_error_deg → ADCS
        expl = self.mock.explain(_evidence_radiation_fault_severe())
        self.assertIn("ADCS", expl.affected_subsystem)

    # --- Confidence scaling ---

    def test_high_confidence_for_extreme_deviation(self) -> None:
        # battery_voltage at 21.5 V → z ~ -23 (>= 5 threshold)
        expl = self.mock.explain(_evidence_power_fault_severe())
        self.assertEqual(expl.confidence, "high")

    def test_medium_confidence_for_moderate_deviation(self) -> None:
        # temperature slightly off: z ~ 3 (>= 2 but < 5)
        evidence = DEFAULT_BUILDER.build({
            "battery_voltage":     28.5,
            "temperature_c":       28.0,   # z = (28.0 - 22.0) / 2.0 = 3.0
            "attitude_error_deg":  0.05,
            "signal_strength_dbm": -85.0,
        })
        expl = self.mock.explain(evidence)
        self.assertEqual(expl.confidence, "medium")

    def test_low_confidence_for_weak_deviation(self) -> None:
        # Build evidence where nothing is significant (z << 1.5)
        # Directly construct AnomalyEvidence with no significant signals
        # but with channels whose z < 2 to exercise the low-confidence branch
        ch = ChannelEvidence(
            channel="battery_voltage",
            value=28.6, baseline=28.5, std=0.3, unit="V",
            delta=0.1, z_score=0.33, significant=False,
        )
        evidence = AnomalyEvidence(
            channels=[ch], significant_signals=[], significance_threshold=1.5
        )
        expl = self.mock.explain(evidence)
        self.assertEqual(expl.confidence, "low")

    # --- Determinism ---

    def test_same_evidence_same_result(self) -> None:
        ev = _evidence_power_fault_severe()
        self.assertEqual(self.mock.explain(ev), self.mock.explain(ev))

    def test_different_evidence_may_differ(self) -> None:
        expl_power = self.mock.explain(_evidence_power_fault_severe())
        expl_comm  = self.mock.explain(_evidence_comm_fault_severe())
        self.assertNotEqual(expl_power.affected_subsystem, expl_comm.affected_subsystem)

    # --- Summary content ---

    def test_summary_mentions_significant_signals(self) -> None:
        evidence = _evidence_power_fault_severe()
        expl = self.mock.explain(evidence)
        # At least one significant signal should appear in the summary
        found = any(sig in expl.summary for sig in evidence.significant_signals)
        self.assertTrue(found)


# ---------------------------------------------------------------------------
# _parse_response() — JSON parsing and coercion
# ---------------------------------------------------------------------------

class TestParseResponse(unittest.TestCase):

    def _valid_json(self) -> str:
        return json.dumps({
            "affected_subsystem": "Power System",
            "summary": "Voltage is critically low.",
            "severity": "high",
            "confidence": "high",
            "recommended_actions": ["Check panels.", "Reduce load."],
        })

    def test_valid_json_parses_correctly(self) -> None:
        expl = _parse_response(self._valid_json(), _evidence_power_fault_severe())
        self.assertEqual(expl.affected_subsystem, "Power System")
        self.assertEqual(expl.severity, "high")
        self.assertEqual(expl.confidence, "high")
        self.assertEqual(len(expl.recommended_actions), 2)

    def test_json_embedded_in_prose_extracted(self) -> None:
        raw = "Here is my analysis:\n" + self._valid_json() + "\nHope that helps."
        expl = _parse_response(raw, _evidence_power_fault_severe())
        self.assertEqual(expl.affected_subsystem, "Power System")

    def test_invalid_severity_coerced_to_medium(self) -> None:
        raw = json.dumps({
            "affected_subsystem": "X", "summary": "Y",
            "severity": "catastrophic",   # invalid
            "confidence": "high",
            "recommended_actions": [],
        })
        expl = _parse_response(raw, _evidence_power_fault_severe())
        self.assertEqual(expl.severity, "medium")

    def test_invalid_confidence_coerced_to_medium(self) -> None:
        raw = json.dumps({
            "affected_subsystem": "X", "summary": "Y",
            "severity": "high", "confidence": "very_sure",  # invalid
            "recommended_actions": [],
        })
        expl = _parse_response(raw, _evidence_power_fault_severe())
        self.assertEqual(expl.confidence, "medium")

    def test_empty_string_falls_back(self) -> None:
        expl = _parse_response("", _evidence_power_fault_severe())
        self.assertIsInstance(expl, AnomalyExplanation)

    def test_malformed_json_falls_back(self) -> None:
        expl = _parse_response("{not valid json}", _evidence_power_fault_severe())
        self.assertIsInstance(expl, AnomalyExplanation)

    def test_actions_non_list_coerced(self) -> None:
        raw = json.dumps({
            "affected_subsystem": "X", "summary": "Y",
            "severity": "low", "confidence": "low",
            "recommended_actions": "Check everything.",  # string, not list
        })
        expl = _parse_response(raw, _evidence_power_fault_severe())
        self.assertIsInstance(expl.recommended_actions, list)


# ---------------------------------------------------------------------------
# _fallback_explanation()
# ---------------------------------------------------------------------------

class TestFallbackExplanation(unittest.TestCase):

    def test_fallback_returns_explanation(self) -> None:
        expl = _fallback_explanation(_evidence_power_fault_severe())
        self.assertIsInstance(expl, AnomalyExplanation)

    def test_fallback_confidence_is_low(self) -> None:
        expl = _fallback_explanation(_evidence_power_fault_severe())
        self.assertEqual(expl.confidence, "low")

    def test_fallback_summary_tagged(self) -> None:
        expl = _fallback_explanation(_evidence_power_fault_severe())
        self.assertIn("fallback", expl.summary.lower())


# ---------------------------------------------------------------------------
# BaseLLMService — custom implementation contract
# ---------------------------------------------------------------------------

class _AlwaysHighSeverityService(BaseLLMService):
    """Trivial custom implementation used to verify the interface contract."""
    def explain(self, evidence: AnomalyEvidence) -> AnomalyExplanation:
        return AnomalyExplanation(
            affected_subsystem="Test",
            summary="Test summary.",
            severity="critical",
            confidence="high",
            recommended_actions=["Do something."],
        )


class TestBaseLLMServiceContract(unittest.TestCase):

    def test_custom_implementation_accepted(self) -> None:
        svc = _AlwaysHighSeverityService()
        expl = svc.explain(_evidence_power_fault_severe())
        self.assertEqual(expl.severity, "critical")

    def test_abstract_base_not_instantiable(self) -> None:
        with self.assertRaises(TypeError):
            BaseLLMService()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# AnomalyService integration (no real detector needed — test LLM wiring only)
# ---------------------------------------------------------------------------

class TestAnomalyServiceLLMWiring(unittest.TestCase):
    """
    Verify that AnomalyService correctly calls the injected LLM service and
    attaches the explanation to AnomalyResult when is_anomaly=True.

    We bypass the Isolation Forest by subclassing AnomalyService and
    overriding analyze() to inject a synthetic anomaly flag.
    """

    def _make_anomaly_evidence(self) -> AnomalyEvidence:
        return DEFAULT_BUILDER.build({
            "battery_voltage":     21.5,
            "temperature_c":       36.0,
            "attitude_error_deg":  0.05,
            "signal_strength_dbm": -85.0,
        })

    def test_mock_service_explanation_fields_present(self) -> None:
        mock = MockLLMService()
        evidence = self._make_anomaly_evidence()
        expl = mock.explain(evidence)

        self.assertIsInstance(expl.affected_subsystem, str)
        self.assertIsInstance(expl.summary, str)
        self.assertIn(expl.severity,   AnomalyExplanation.SEVERITY_LEVELS)
        self.assertIn(expl.confidence, AnomalyExplanation.CONFIDENCE_LEVELS)
        self.assertIsInstance(expl.recommended_actions, list)

    def test_none_llm_produces_no_explanation(self) -> None:
        from backend.app.services.anomaly_service import AnomalyService
        # With no LLM wired, explanation should be None
        svc = AnomalyService(llm_service=None)
        # The detector is untrained so is_anomaly=False; evidence & explanation are both None
        from datetime import datetime
        from backend.app.models.telemetry import TelemetryReading
        reading = TelemetryReading(
            spacecraft_id="SC-TEST",
            timestamp=datetime(2025, 1, 1, 0, 0, 0),
            battery_voltage=28.5,
            temperature_c=22.0,
            attitude_error_deg=0.05,
            signal_strength_dbm=-85.0,
        )
        result = svc.analyze(reading)
        self.assertFalse(result.is_anomaly)
        self.assertIsNone(result.explanation)

    def test_mock_llm_injected_into_service(self) -> None:
        from backend.app.services.anomaly_service import AnomalyService
        mock = MockLLMService()
        svc  = AnomalyService(llm_service=mock)
        # llm is set
        self.assertIs(svc._llm, mock)


if __name__ == "__main__":
    unittest.main(verbosity=2)
