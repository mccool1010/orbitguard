"""
Evidence builder for OrbitGuard anomaly events.

When the anomaly detector flags a telemetry reading, this module produces a
structured AnomalyEvidence object that captures:

  - The observed sensor value for every channel
  - The normal baseline (mean ± std) for each channel
  - The signed difference from the baseline mean
  - The deviation expressed in standard deviations (z-score)
  - A list of significantly changed signals (|z| >= significance_threshold)

The evidence is deterministic: given the same reading and the same baseline
statistics it always produces the same result.  No ML model, LLM, or external
call is involved.

Typical usage
-------------
    from ml.evidence.builder import EvidenceBuilder, ChannelStats

    baseline = {
        "battery_voltage":     ChannelStats(mean=28.5, std=0.3,  unit="V"),
        "temperature_c":       ChannelStats(mean=22.0, std=2.0,  unit="deg C"),
        "attitude_error_deg":  ChannelStats(mean=0.05, std=0.02, unit="deg"),
        "signal_strength_dbm": ChannelStats(mean=-85.0, std=3.0, unit="dBm"),
    }
    builder = EvidenceBuilder(baseline)
    evidence = builder.build({"battery_voltage": 21.3, ...})
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChannelStats:
    """
    Normal operating statistics for one telemetry channel.

    Attributes
    ----------
    mean  Expected value under nominal conditions.
    std   Standard deviation under nominal conditions.  Must be > 0.
    unit  Physical unit string for display purposes (e.g. "V", "deg C").
    low   Optional hard lower limit; None means no defined lower bound.
    high  Optional hard upper limit; None means no defined upper bound.
    """
    mean: float
    std: float
    unit: str = ""
    low: Optional[float] = None
    high: Optional[float] = None

    def __post_init__(self) -> None:
        if self.std <= 0:
            raise ValueError(f"ChannelStats.std must be > 0, got {self.std}")


@dataclass(frozen=True)
class ChannelEvidence:
    """
    Evidence for a single telemetry channel in one anomalous reading.

    Attributes
    ----------
    channel     Sensor name (matches TelemetryReading field name).
    value       Observed value in this reading.
    baseline    Expected (mean) value under normal conditions.
    std         Standard deviation under normal conditions.
    unit        Physical unit string.
    delta       Signed difference: value - baseline.
    z_score     delta / std  (positive = above normal, negative = below normal).
    significant True when |z_score| >= the builder's significance_threshold.
    """
    channel: str
    value: float
    baseline: float
    std: float
    unit: str
    delta: float
    z_score: float
    significant: bool


@dataclass(frozen=True)
class AnomalyEvidence:
    """
    Full structured evidence for one flagged telemetry reading.

    Attributes
    ----------
    channels            Evidence for every channel in the reading.
    significant_signals Names of channels with |z| >= significance_threshold,
                        sorted by |z_score| descending (most deviant first).
    significance_threshold
                        The |z| threshold used to populate significant_signals.
    """
    channels: list[ChannelEvidence]
    significant_signals: list[str]
    significance_threshold: float

    def get_channel(self, name: str) -> Optional[ChannelEvidence]:
        """Return the ChannelEvidence for ``name``, or None if not found."""
        for ch in self.channels:
            if ch.channel == name:
                return ch
        return None


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

class EvidenceBuilder:
    """
    Builds AnomalyEvidence from a raw telemetry reading and a baseline.

    Parameters
    ----------
    baseline               Dict mapping channel name -> ChannelStats.
                           Only channels present in this dict are analysed;
                           extra keys in the reading are silently ignored.
    significance_threshold Minimum |z-score| for a channel to be listed in
                           significant_signals.  Default 1.5 — conservative
                           enough to surface moderate anomalies while avoiding
                           noise.
    """

    def __init__(
        self,
        baseline: dict[str, ChannelStats],
        significance_threshold: float = 1.5,
    ) -> None:
        if not baseline:
            raise ValueError("baseline must contain at least one channel.")
        if significance_threshold <= 0:
            raise ValueError("significance_threshold must be > 0.")
        self._baseline = baseline
        self._threshold = significance_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self, reading: dict[str, float]) -> AnomalyEvidence:
        """
        Produce a structured AnomalyEvidence from a flat sensor-value dict.

        Parameters
        ----------
        reading  Dict mapping channel name -> observed float value.
                 Channels in the baseline that are absent from reading are
                 skipped with a warning; no exception is raised so partial
                 readings are handled gracefully.

        Returns
        -------
        AnomalyEvidence with one ChannelEvidence per channel found in both
        reading and baseline, sorted by |z_score| descending.
        """
        channel_evidences: list[ChannelEvidence] = []

        for channel, stats in self._baseline.items():
            if channel not in reading:
                continue

            value = reading[channel]
            delta = value - stats.mean
            z           = delta / stats.std
            significant = abs(z) >= self._threshold  # compare before rounding

            channel_evidences.append(ChannelEvidence(
                channel=channel,
                value=round(value, 6),
                baseline=stats.mean,
                std=stats.std,
                unit=stats.unit,
                delta=round(delta, 6),
                z_score=round(z, 4),
                significant=significant,
            ))

        # Sort by absolute z-score descending so the most deviant channel is first
        channel_evidences.sort(key=lambda c: abs(c.z_score), reverse=True)

        significant_signals = [
            c.channel for c in channel_evidences if c.significant
        ]

        return AnomalyEvidence(
            channels=channel_evidences,
            significant_signals=significant_signals,
            significance_threshold=self._threshold,
        )


# ---------------------------------------------------------------------------
# Default baseline matching ml/data/synthetic._NORMAL_PARAMS
# ---------------------------------------------------------------------------
#
# Import this pre-built instance when you don't need a custom baseline.
# It mirrors the synthetic data generator's normal operating ranges exactly.

TELEMETRY_BASELINE: dict[str, ChannelStats] = {
    "battery_voltage":     ChannelStats(mean=28.5,  std=0.3,  unit="V",     low=24.0, high=32.0),
    "temperature_c":       ChannelStats(mean=22.0,  std=2.0,  unit="deg C", low=-30.0, high=50.0),
    "attitude_error_deg":  ChannelStats(mean=0.05,  std=0.02, unit="deg",   low=0.0,  high=10.0),
    "signal_strength_dbm": ChannelStats(mean=-85.0, std=3.0,  unit="dBm",   low=-120.0, high=-60.0),
}

DEFAULT_BUILDER = EvidenceBuilder(TELEMETRY_BASELINE)
