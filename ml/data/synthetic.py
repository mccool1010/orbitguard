"""
Synthetic telemetry data generator for development and testing.

Produces a pandas DataFrame with realistic spacecraft telemetry channels.
Normal operating ranges and eight fault scenarios (four fault types × two
severity levels) are defined here; all physical justifications are
documented inline.

Public API (unchanged from v1)
-------------------------------
    generate_normal(n_samples, seed)    -> DataFrame  # no scenario column
    generate_anomalies(n_samples, seed) -> DataFrame  # mixed scenarios, has
                                                      # 'scenario' and
                                                      # 'severity' columns

Scenario API
------------
    generate_scenario(scenario, n_samples, seed) -> DataFrame
        Generate samples for a single named scenario key.

    SCENARIOS  – ordered dict: "<fault>_<severity>" -> ScenarioSpec
                 Keys: power_fault_severe, power_fault_moderate,
                       thermal_fault_severe, thermal_fault_moderate,
                       comm_fault_severe, comm_fault_moderate,
                       radiation_fault_severe, radiation_fault_moderate

    FEATURE_COLUMNS – list of channel names fed to the ML model.
                      'scenario' and 'severity' are NEVER in this list.

Telemetry channels
------------------
    battery_voltage      (V)     Normal: 28.5 +/- 0.3
    temperature_c        (deg C) Normal: 22.0 +/- 2.0
    attitude_error_deg   (deg)   Normal: 0.05 +/- 0.02
    signal_strength_dbm  (dBm)   Normal: -85.0 +/- 3.0

Severity tiers
--------------
    severe    – Values well outside the normal operating envelope.
                Easy for an unsupervised detector to catch.
    moderate  – Values that drift toward the edge of the normal envelope
                with realistic noise.  Harder to detect; overlap with the
                tail of the normal distribution is intentional.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Normal operating ranges  (mean, std)
# ---------------------------------------------------------------------------
_NORMAL_PARAMS: dict[str, tuple[float, float]] = {
    "battery_voltage":     (28.5,  0.3),
    "temperature_c":       (22.0,  2.0),
    "attitude_error_deg":  (0.05,  0.02),
    "signal_strength_dbm": (-85.0, 3.0),
}

FEATURE_COLUMNS: list[str] = list(_NORMAL_PARAMS.keys())


# ---------------------------------------------------------------------------
# Scenario specification
# ---------------------------------------------------------------------------

@dataclass
class ScenarioSpec:
    """
    Describes one fault scenario as a set of per-channel overrides.

    Each override is a callable ``(rng, n_samples) -> np.ndarray`` so that
    any distribution can be used.  Channels not listed in ``overrides`` are
    drawn from their normal range, ensuring the detector must respond to the
    combination of signals rather than a single extreme channel.

    Attributes
    ----------
    name        Fault-type label (e.g. 'power_fault'), stored in the
                'scenario' column.  Never fed to the ML model.
    severity    'severe' or 'moderate', stored in the 'severity' column.
                Never fed to the ML model.
    description Physical explanation for documentation / future LLM prompts.
    overrides   Dict mapping channel name -> (rng, n) -> np.ndarray.
    """
    name: str
    severity: str
    description: str
    overrides: dict[str, Callable[[np.random.Generator, int], np.ndarray]] = field(
        default_factory=dict
    )


# ---------------------------------------------------------------------------
# Helper: Gaussian noise around a shifted mean
# ---------------------------------------------------------------------------
def _noisy(center: float, noise_std: float) -> Callable[[np.random.Generator, int], np.ndarray]:
    """Return a lambda that samples N(center, noise_std)."""
    return lambda rng, n: rng.normal(center, noise_std, n)


# ---------------------------------------------------------------------------
# SEVERE scenarios  (existing behaviour, unchanged)
# ---------------------------------------------------------------------------
#
# Values are well outside the normal operating envelope — typically 5-10σ
# from the normal mean.  An Isolation Forest trained on normal data will
# reliably isolate these readings.

_SEVERE: dict[str, ScenarioSpec] = {

    # ----------------------------------------------------------------
    # Power fault — severe
    # Cause: complete battery cell failure or full solar-panel shadowing.
    # battery_voltage: 21–24 V  (normal min ~27.6 V; deficit = 4–7 V = 13–23σ)
    # temperature_c:   32–40 °C (normal max ~26 °C; excess = 6–14 °C = 3–7σ)
    # ----------------------------------------------------------------
    "power_fault_severe": ScenarioSpec(
        name="power_fault",
        severity="severe",
        description=(
            "Complete battery cell failure or solar-panel shadowing: "
            "bus voltage collapses, regulators overheat severely."
        ),
        overrides={
            "battery_voltage": lambda rng, n: rng.uniform(21.0, 24.0, n),
            "temperature_c":   lambda rng, n: rng.uniform(32.0, 40.0, n),
        },
    ),

    # ----------------------------------------------------------------
    # Thermal fault — severe
    # Cause: total heater failure during deep eclipse.
    # temperature_c:      -20 to -5 °C  (normal min ~18 °C; deficit = 23–38 °C = 11–19σ)
    # attitude_error_deg: 0.15–0.35 deg (normal max ~0.09; excess = 3–13σ)
    # ----------------------------------------------------------------
    "thermal_fault_severe": ScenarioSpec(
        name="thermal_fault",
        severity="severe",
        description=(
            "Total heater failure during deep eclipse: "
            "temperature collapses, frozen actuators cause large pointing error."
        ),
        overrides={
            "temperature_c":      lambda rng, n: rng.uniform(-20.0, -5.0, n),
            "attitude_error_deg": lambda rng, n: rng.uniform(0.15,  0.35, n),
        },
    ),

    # ----------------------------------------------------------------
    # Communication fault — severe
    # Cause: antenna hardware failure / complete link loss.
    # signal_strength_dbm: -115 to -105 dBm  (normal mean -85; deficit = 20–30 dBm = 7–10σ)
    # attitude_error_deg:  0.20–0.45 deg     (ACS in ground-station search slew)
    # ----------------------------------------------------------------
    "comm_fault_severe": ScenarioSpec(
        name="comm_fault",
        severity="severe",
        description=(
            "Antenna hardware failure or complete link loss: "
            "signal drops far below floor, ACS slews to search for ground station."
        ),
        overrides={
            "signal_strength_dbm": lambda rng, n: rng.uniform(-115.0, -105.0, n),
            "attitude_error_deg":  lambda rng, n: rng.uniform(0.20,   0.45,   n),
        },
    ),

    # ----------------------------------------------------------------
    # Radiation fault — severe
    # Cause: direct SEU hit corrupts ACS registers during SAA crossing.
    # attitude_error_deg:  1.5–5.0 deg   (normal max ~0.09; excess = 72–247σ)
    # battery_voltage:     26.0–27.5 V   (protection circuit trips; deficit ~1–2.5 V = 3–8σ)
    # signal_strength_dbm: -95 to -88 dBm (antenna carried off-point; degradation 3–10 dBm = 1–3σ)
    # ----------------------------------------------------------------
    "radiation_fault_severe": ScenarioSpec(
        name="radiation_fault",
        severity="severe",
        description=(
            "SEU from cosmic ray / SAA crossing: "
            "large attitude spike, protection circuit trips, link degrades."
        ),
        overrides={
            "attitude_error_deg":  lambda rng, n: rng.uniform(1.5,   5.0,   n),
            "battery_voltage":     lambda rng, n: rng.uniform(26.0,  27.5,  n),
            "signal_strength_dbm": lambda rng, n: rng.uniform(-95.0, -88.0, n),
        },
    ),
}


# ---------------------------------------------------------------------------
# MODERATE scenarios  (new — subtle deviations with realistic noise)
# ---------------------------------------------------------------------------
#
# Values drift toward the edge of the normal envelope rather than far beyond
# it.  Overlap with the tail of the normal distribution is intentional — some
# samples will be indistinguishable from noise.  These are designed to stress-
# test the detector and reveal its recall floor.
#
# Design principle: each affected channel is shifted by roughly 2–4σ from the
# normal mean (compared to 10–20σ in the severe tier), with Gaussian noise
# matching the normal channel std so the boundary is blurry.

_MODERATE: dict[str, ScenarioSpec] = {

    # ----------------------------------------------------------------
    # Power fault — moderate
    # Cause: partial battery capacity loss / brief panel shadowing.
    # battery_voltage: N(27.2, 0.3)  — ~4σ below normal mean (28.5 V)
    #                  Occasionally overlaps the low tail of normal.
    # temperature_c:   N(28.0, 1.5)  — ~3σ above normal mean (22 °C)
    # ----------------------------------------------------------------
    "power_fault_moderate": ScenarioSpec(
        name="power_fault",
        severity="moderate",
        description=(
            "Partial battery capacity loss or brief panel shadowing: "
            "voltage dips slightly, mild regulator warming."
        ),
        overrides={
            "battery_voltage": _noisy(27.2, 0.3),
            "temperature_c":   _noisy(28.0, 1.5),
        },
    ),

    # ----------------------------------------------------------------
    # Thermal fault — moderate
    # Cause: heater running at reduced power; spacecraft entering penumbra.
    # temperature_c:      N(12.0, 2.0)  — ~5σ below normal mean (22 °C)
    #                     Tail extends into normal range occasionally.
    # attitude_error_deg: N(0.10, 0.02) — ~2.5σ above normal mean (0.05 deg)
    # ----------------------------------------------------------------
    "thermal_fault_moderate": ScenarioSpec(
        name="thermal_fault",
        severity="moderate",
        description=(
            "Heater at reduced power or partial eclipse: "
            "mild temperature drop, slight actuator sluggishness."
        ),
        overrides={
            "temperature_c":      _noisy(12.0, 2.0),
            "attitude_error_deg": _noisy(0.10, 0.02),
        },
    ),

    # ----------------------------------------------------------------
    # Communication fault — moderate
    # Cause: minor antenna mispointing or elevated atmospheric interference.
    # signal_strength_dbm: N(-95.0, 3.0)  — ~3σ below normal mean (-85 dBm)
    #                       Normal tail extends to ~-94 dBm, so overlap exists.
    # attitude_error_deg:  N(0.09,  0.02) — ~2σ above normal mean (0.05 deg)
    # ----------------------------------------------------------------
    "comm_fault_moderate": ScenarioSpec(
        name="comm_fault",
        severity="moderate",
        description=(
            "Minor antenna mispointing or atmospheric interference: "
            "signal degrades slightly, small increase in pointing error."
        ),
        overrides={
            "signal_strength_dbm": _noisy(-95.0, 3.0),
            "attitude_error_deg":  _noisy(0.09,  0.02),
        },
    ),

    # ----------------------------------------------------------------
    # Radiation fault — moderate
    # Cause: low-energy SEU or near-miss particle track (sub-threshold hit).
    # attitude_error_deg:  N(0.15, 0.03)  — ~5σ above normal mean
    # battery_voltage:     N(27.8, 0.3)   — ~2.3σ below normal mean
    # signal_strength_dbm: N(-90.0, 3.0)  — ~1.7σ below normal mean
    # ----------------------------------------------------------------
    "radiation_fault_moderate": ScenarioSpec(
        name="radiation_fault",
        severity="moderate",
        description=(
            "Low-energy SEU or sub-threshold particle hit: "
            "small attitude jitter, minor voltage transient, marginal link margin."
        ),
        overrides={
            "attitude_error_deg":  _noisy(0.15,  0.03),
            "battery_voltage":     _noisy(27.8,  0.3),
            "signal_strength_dbm": _noisy(-90.0, 3.0),
        },
    ),
}


# ---------------------------------------------------------------------------
# Combined registry — severe first, then moderate (stable insertion order)
# ---------------------------------------------------------------------------
SCENARIOS: dict[str, ScenarioSpec] = {**_SEVERE, **_MODERATE}


# ---------------------------------------------------------------------------
# Public generators
# ---------------------------------------------------------------------------

def generate_normal(n_samples: int = 1000, seed: int = 0) -> pd.DataFrame:
    """
    Generate ``n_samples`` rows of synthetic normal telemetry.

    Returns a DataFrame whose columns match FEATURE_COLUMNS only
    (no metadata columns, no 'scenario', no 'severity').
    """
    rng = np.random.default_rng(seed)
    data = {
        ch: rng.normal(mean, std, n_samples)
        for ch, (mean, std) in _NORMAL_PARAMS.items()
    }
    return pd.DataFrame(data)


def generate_scenario(
    scenario: str,
    n_samples: int = 50,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Generate ``n_samples`` rows for a single named scenario key.

    Non-overridden channels are drawn from their normal distribution.
    The returned DataFrame includes the feature columns plus two metadata
    columns ('scenario', 'severity') that are never passed to the model.

    Parameters
    ----------
    scenario  : key in SCENARIOS (e.g. 'power_fault_severe')
    n_samples : number of rows to produce
    seed      : random seed for reproducibility
    """
    if scenario not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario '{scenario}'. Valid options: {list(SCENARIOS)}"
        )
    spec = SCENARIOS[scenario]
    rng  = np.random.default_rng(seed)

    data: dict[str, np.ndarray] = {}
    for ch, (mean, std) in _NORMAL_PARAMS.items():
        if ch in spec.overrides:
            data[ch] = spec.overrides[ch](rng, n_samples)
        else:
            data[ch] = rng.normal(mean, std, n_samples)

    df = pd.DataFrame(data)
    df["scenario"] = spec.name
    df["severity"] = spec.severity
    return df


def generate_anomalies(n_samples: int = 50, seed: int = 99) -> pd.DataFrame:
    """
    Generate ``n_samples`` anomalous rows by cycling through all scenarios
    (both severity levels) evenly.

    Includes 'scenario' and 'severity' metadata columns.  Drop them before
    passing to the model:
        df = generate_anomalies().drop(columns=["scenario", "severity"])
    """
    scenario_keys = list(SCENARIOS)
    n_scenarios   = len(scenario_keys)
    base, remainder = divmod(n_samples, n_scenarios)
    counts = [base + (1 if i < remainder else 0) for i in range(n_scenarios)]

    frames: list[pd.DataFrame] = []
    for i, (key, count) in enumerate(zip(scenario_keys, counts)):
        frames.append(generate_scenario(key, n_samples=count, seed=seed + i))

    return pd.concat(frames, ignore_index=True)
