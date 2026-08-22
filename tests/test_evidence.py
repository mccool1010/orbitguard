"""
Unit tests for ml.evidence.builder.

Run from the project root:
    python -m unittest tests.test_evidence -v
    python tests/test_evidence.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest

from ml.evidence.builder import (
    AnomalyEvidence,
    ChannelEvidence,
    ChannelStats,
    EvidenceBuilder,
    TELEMETRY_BASELINE,
    DEFAULT_BUILDER,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _builder(threshold: float = 1.5) -> EvidenceBuilder:
    baseline = {
        "battery_voltage":     ChannelStats(mean=28.5, std=0.3,  unit="V"),
        "temperature_c":       ChannelStats(mean=22.0, std=2.0,  unit="deg C"),
        "attitude_error_deg":  ChannelStats(mean=0.05, std=0.02, unit="deg"),
        "signal_strength_dbm": ChannelStats(mean=-85.0, std=3.0, unit="dBm"),
    }
    return EvidenceBuilder(baseline, significance_threshold=threshold)


def _normal_reading() -> dict[str, float]:
    return {
        "battery_voltage": 28.5,
        "temperature_c": 22.0,
        "attitude_error_deg": 0.05,
        "signal_strength_dbm": -85.0,
    }


# ---------------------------------------------------------------------------
# ChannelStats
# ---------------------------------------------------------------------------

class TestChannelStats(unittest.TestCase):

    def test_valid_construction(self) -> None:
        s = ChannelStats(mean=28.5, std=0.3, unit="V")
        self.assertEqual(s.mean, 28.5)
        self.assertEqual(s.std, 0.3)
        self.assertEqual(s.unit, "V")

    def test_optional_limits_default_none(self) -> None:
        s = ChannelStats(mean=0.0, std=1.0)
        self.assertIsNone(s.low)
        self.assertIsNone(s.high)

    def test_limits_stored(self) -> None:
        s = ChannelStats(mean=0.0, std=1.0, low=-5.0, high=5.0)
        self.assertEqual(s.low, -5.0)
        self.assertEqual(s.high, 5.0)

    def test_zero_std_raises(self) -> None:
        with self.assertRaises(ValueError):
            ChannelStats(mean=0.0, std=0.0)

    def test_negative_std_raises(self) -> None:
        with self.assertRaises(ValueError):
            ChannelStats(mean=0.0, std=-1.0)


# ---------------------------------------------------------------------------
# EvidenceBuilder construction
# ---------------------------------------------------------------------------

class TestEvidenceBuilderConstruction(unittest.TestCase):

    def test_empty_baseline_raises(self) -> None:
        with self.assertRaises(ValueError):
            EvidenceBuilder({})

    def test_zero_threshold_raises(self) -> None:
        baseline = {"x": ChannelStats(mean=0.0, std=1.0)}
        with self.assertRaises(ValueError):
            EvidenceBuilder(baseline, significance_threshold=0.0)

    def test_negative_threshold_raises(self) -> None:
        baseline = {"x": ChannelStats(mean=0.0, std=1.0)}
        with self.assertRaises(ValueError):
            EvidenceBuilder(baseline, significance_threshold=-1.0)


# ---------------------------------------------------------------------------
# build() — basic correctness
# ---------------------------------------------------------------------------

class TestBuildBasic(unittest.TestCase):

    def setUp(self) -> None:
        self.builder = _builder()

    def test_returns_anomaly_evidence(self) -> None:
        ev = self.builder.build(_normal_reading())
        self.assertIsInstance(ev, AnomalyEvidence)

    def test_channel_count_matches_baseline(self) -> None:
        ev = self.builder.build(_normal_reading())
        self.assertEqual(len(ev.channels), 4)

    def test_each_channel_is_channel_evidence(self) -> None:
        ev = self.builder.build(_normal_reading())
        for ch in ev.channels:
            self.assertIsInstance(ch, ChannelEvidence)

    def test_exact_mean_gives_zero_delta_and_z(self) -> None:
        ev = self.builder.build(_normal_reading())
        bv = ev.get_channel("battery_voltage")
        self.assertIsNotNone(bv)
        self.assertAlmostEqual(bv.delta,   0.0, places=9)
        self.assertAlmostEqual(bv.z_score, 0.0, places=9)

    def test_delta_is_value_minus_baseline(self) -> None:
        reading = _normal_reading()
        reading["battery_voltage"] = 27.0       # delta = 27.0 - 28.5 = -1.5
        ev = self.builder.build(reading)
        bv = ev.get_channel("battery_voltage")
        self.assertAlmostEqual(bv.delta, -1.5, places=6)

    def test_z_score_is_delta_over_std(self) -> None:
        reading = _normal_reading()
        reading["battery_voltage"] = 27.0       # z = -1.5 / 0.3 = -5.0
        ev = self.builder.build(reading)
        bv = ev.get_channel("battery_voltage")
        self.assertAlmostEqual(bv.z_score, -5.0, places=4)

    def test_unit_propagated_from_baseline(self) -> None:
        ev = self.builder.build(_normal_reading())
        bv = ev.get_channel("battery_voltage")
        self.assertEqual(bv.unit, "V")

    def test_baseline_value_propagated(self) -> None:
        ev = self.builder.build(_normal_reading())
        bv = ev.get_channel("battery_voltage")
        self.assertAlmostEqual(bv.baseline, 28.5, places=9)


# ---------------------------------------------------------------------------
# build() — significance flag
# ---------------------------------------------------------------------------

class TestSignificance(unittest.TestCase):

    def test_normal_reading_no_significant_signals(self) -> None:
        ev = _builder(threshold=1.5).build(_normal_reading())
        self.assertEqual(ev.significant_signals, [])
        for ch in ev.channels:
            self.assertFalse(ch.significant)

    def test_channel_above_threshold_is_significant(self) -> None:
        # z = (28.5 + 0.6) - 28.5) / 0.3 = 0.6/0.3 = 2.0 — clearly above 1.5
        reading = _normal_reading()
        reading["battery_voltage"] = 28.5 + 0.6   # z = +2.0
        ev = _builder(threshold=1.5).build(reading)
        bv = ev.get_channel("battery_voltage")
        self.assertTrue(bv.significant)
        self.assertIn("battery_voltage", ev.significant_signals)

    def test_channel_just_below_threshold_not_significant(self) -> None:
        # z = 0.3/0.3 = 1.0 — clearly below 1.5
        reading = _normal_reading()
        reading["battery_voltage"] = 28.5 + 0.3   # z = +1.0
        ev = _builder(threshold=1.5).build(reading)
        bv = ev.get_channel("battery_voltage")
        self.assertFalse(bv.significant)

    def test_negative_z_can_be_significant(self) -> None:
        reading = _normal_reading()
        reading["battery_voltage"] = 28.5 - 0.3 * 5.0   # z = -5.0
        ev = _builder(threshold=1.5).build(reading)
        bv = ev.get_channel("battery_voltage")
        self.assertTrue(bv.significant)
        self.assertIn("battery_voltage", ev.significant_signals)

    def test_multiple_significant_channels(self) -> None:
        reading = {
            "battery_voltage":     21.0,   # z ~ -25
            "temperature_c":       40.0,   # z = +9
            "attitude_error_deg":  0.05,   # z = 0  (normal)
            "signal_strength_dbm": -85.0,  # z = 0  (normal)
        }
        ev = _builder(threshold=1.5).build(reading)
        self.assertIn("battery_voltage",     ev.significant_signals)
        self.assertIn("temperature_c",       ev.significant_signals)
        self.assertNotIn("attitude_error_deg",  ev.significant_signals)
        self.assertNotIn("signal_strength_dbm", ev.significant_signals)

    def test_significance_threshold_stored_on_evidence(self) -> None:
        ev = _builder(threshold=2.0).build(_normal_reading())
        self.assertEqual(ev.significance_threshold, 2.0)


# ---------------------------------------------------------------------------
# build() — sort order
# ---------------------------------------------------------------------------

class TestSortOrder(unittest.TestCase):

    def test_channels_sorted_by_abs_z_descending(self) -> None:
        # battery_voltage: z ~ -25, temperature_c: z = +9, others ~ 0
        reading = {
            "battery_voltage":     21.0,
            "temperature_c":       40.0,
            "attitude_error_deg":  0.05,
            "signal_strength_dbm": -85.0,
        }
        ev = _builder().build(reading)
        z_scores = [abs(ch.z_score) for ch in ev.channels]
        self.assertEqual(z_scores, sorted(z_scores, reverse=True))

    def test_significant_signals_ordered_by_abs_z_descending(self) -> None:
        reading = {
            "battery_voltage":     21.0,   # z ~ -25 (larger deviation)
            "temperature_c":       40.0,   # z = +9  (smaller deviation)
            "attitude_error_deg":  0.05,
            "signal_strength_dbm": -85.0,
        }
        ev = _builder().build(reading)
        self.assertEqual(ev.significant_signals[0], "battery_voltage")
        self.assertEqual(ev.significant_signals[1], "temperature_c")


# ---------------------------------------------------------------------------
# build() — robustness
# ---------------------------------------------------------------------------

class TestBuildRobustness(unittest.TestCase):

    def test_extra_keys_in_reading_are_ignored(self) -> None:
        reading = _normal_reading()
        reading["unknown_sensor"] = 999.9
        ev = _builder().build(reading)
        self.assertEqual(len(ev.channels), 4)
        self.assertIsNone(ev.get_channel("unknown_sensor"))

    def test_missing_channel_in_reading_is_skipped(self) -> None:
        reading = _normal_reading()
        del reading["battery_voltage"]
        ev = _builder().build(reading)
        self.assertEqual(len(ev.channels), 3)
        self.assertIsNone(ev.get_channel("battery_voltage"))

    def test_get_channel_returns_none_for_missing(self) -> None:
        ev = _builder().build(_normal_reading())
        self.assertIsNone(ev.get_channel("no_such_channel"))


# ---------------------------------------------------------------------------
# TELEMETRY_BASELINE and DEFAULT_BUILDER
# ---------------------------------------------------------------------------

class TestDefaults(unittest.TestCase):

    def test_telemetry_baseline_has_all_channels(self) -> None:
        expected = {"battery_voltage", "temperature_c", "attitude_error_deg", "signal_strength_dbm"}
        self.assertEqual(set(TELEMETRY_BASELINE.keys()), expected)

    def test_telemetry_baseline_stats_match_synthetic_params(self) -> None:
        self.assertAlmostEqual(TELEMETRY_BASELINE["battery_voltage"].mean,     28.5)
        self.assertAlmostEqual(TELEMETRY_BASELINE["temperature_c"].mean,       22.0)
        self.assertAlmostEqual(TELEMETRY_BASELINE["attitude_error_deg"].mean,   0.05)
        self.assertAlmostEqual(TELEMETRY_BASELINE["signal_strength_dbm"].mean, -85.0)

    def test_default_builder_is_evidence_builder(self) -> None:
        self.assertIsInstance(DEFAULT_BUILDER, EvidenceBuilder)

    def test_default_builder_produces_evidence(self) -> None:
        ev = DEFAULT_BUILDER.build(_normal_reading())
        self.assertIsInstance(ev, AnomalyEvidence)
        self.assertEqual(len(ev.channels), 4)

    def test_default_builder_flags_power_fault(self) -> None:
        # Simulate a severe power fault: voltage=21.5 V, temp=36 °C
        reading = _normal_reading()
        reading["battery_voltage"] = 21.5
        reading["temperature_c"]   = 36.0
        ev = DEFAULT_BUILDER.build(reading)
        self.assertIn("battery_voltage", ev.significant_signals)
        self.assertIn("temperature_c",   ev.significant_signals)


if __name__ == "__main__":
    unittest.main(verbosity=2)
