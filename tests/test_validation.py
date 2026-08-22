"""
Test input validation on TelemetryReading (Phase 2/14).

Covers:
 - NaN / Inf rejection for all sensor channels
 - Range validation (battery 0-100V, temp -273.15 to 500°C, etc.)
 - Empty spacecraft_id rejection
 - Boundary values
"""
from __future__ import annotations

import math
import unittest

from pydantic import ValidationError

from backend.app.models.telemetry import TelemetryReading


def _base_payload(**overrides) -> dict:
    """Return a valid TelemetryReading payload with optional overrides."""
    base = {
        "spacecraft_id": "SC-001",
        "timestamp": "2025-01-15T10:30:00Z",
        "battery_voltage": 28.5,
        "temperature_c": 22.0,
        "attitude_error_deg": 0.05,
        "signal_strength_dbm": -85.0,
    }
    base.update(overrides)
    return base


class TestSpacecraftIdValidation(unittest.TestCase):
    """Tests for spacecraft_id validation."""

    def test_empty_spacecraft_id_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(spacecraft_id=""))

    def test_whitespace_only_spacecraft_id_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(spacecraft_id="   "))

    def test_valid_spacecraft_id_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(spacecraft_id="SC-001"))
        self.assertEqual(r.spacecraft_id, "SC-001")

    def test_spacecraft_id_stripped(self) -> None:
        r = TelemetryReading(**_base_payload(spacecraft_id="  SC-002  "))
        self.assertEqual(r.spacecraft_id, "SC-002")


class TestBatteryVoltageValidation(unittest.TestCase):
    """Tests for battery_voltage range and finite checks."""

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(battery_voltage=float("nan")))

    def test_inf_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(battery_voltage=float("inf")))

    def test_neg_inf_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(battery_voltage=float("-inf")))

    def test_below_range_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(battery_voltage=-1.0))

    def test_above_range_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(battery_voltage=101.0))

    def test_zero_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(battery_voltage=0.0))
        self.assertEqual(r.battery_voltage, 0.0)

    def test_max_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(battery_voltage=100.0))
        self.assertEqual(r.battery_voltage, 100.0)

    def test_typical_value_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(battery_voltage=28.5))
        self.assertEqual(r.battery_voltage, 28.5)


class TestTemperatureValidation(unittest.TestCase):
    """Tests for temperature_c range and finite checks."""

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(temperature_c=float("nan")))

    def test_inf_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(temperature_c=float("inf")))

    def test_below_absolute_zero_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(temperature_c=-274.0))

    def test_above_max_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(temperature_c=501.0))

    def test_absolute_zero_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(temperature_c=-273.15))
        self.assertAlmostEqual(r.temperature_c, -273.15)

    def test_max_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(temperature_c=500.0))
        self.assertEqual(r.temperature_c, 500.0)

    def test_negative_temperature_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(temperature_c=-20.0))
        self.assertEqual(r.temperature_c, -20.0)


class TestAttitudeErrorValidation(unittest.TestCase):
    """Tests for attitude_error_deg range and finite checks."""

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(attitude_error_deg=float("nan")))

    def test_negative_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(attitude_error_deg=-0.01))

    def test_above_360_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(attitude_error_deg=361.0))

    def test_zero_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(attitude_error_deg=0.0))
        self.assertEqual(r.attitude_error_deg, 0.0)

    def test_max_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(attitude_error_deg=360.0))
        self.assertEqual(r.attitude_error_deg, 360.0)


class TestSignalStrengthValidation(unittest.TestCase):
    """Tests for signal_strength_dbm range and finite checks."""

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(signal_strength_dbm=float("nan")))

    def test_positive_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(signal_strength_dbm=1.0))

    def test_below_min_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TelemetryReading(**_base_payload(signal_strength_dbm=-201.0))

    def test_zero_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(signal_strength_dbm=0.0))
        self.assertEqual(r.signal_strength_dbm, 0.0)

    def test_min_accepted(self) -> None:
        r = TelemetryReading(**_base_payload(signal_strength_dbm=-200.0))
        self.assertEqual(r.signal_strength_dbm, -200.0)


class TestMissingFields(unittest.TestCase):
    """Tests that required fields raise ValidationError when missing."""

    def test_missing_spacecraft_id(self) -> None:
        p = _base_payload()
        del p["spacecraft_id"]
        with self.assertRaises(ValidationError):
            TelemetryReading(**p)

    def test_missing_battery_voltage(self) -> None:
        p = _base_payload()
        del p["battery_voltage"]
        with self.assertRaises(ValidationError):
            TelemetryReading(**p)

    def test_missing_temperature(self) -> None:
        p = _base_payload()
        del p["temperature_c"]
        with self.assertRaises(ValidationError):
            TelemetryReading(**p)

    def test_missing_timestamp(self) -> None:
        p = _base_payload()
        del p["timestamp"]
        with self.assertRaises(ValidationError):
            TelemetryReading(**p)


if __name__ == "__main__":
    unittest.main()
