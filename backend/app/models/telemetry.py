"""
Pydantic schemas for telemetry request / response payloads.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChannelEvidenceModel(BaseModel):
    """Serialisable evidence for a single telemetry channel."""

    channel: str = Field(..., description="Sensor name")
    value: float = Field(..., description="Observed value in this reading")
    baseline: float = Field(..., description="Expected (mean) value under normal conditions")
    std: float = Field(..., description="Standard deviation under normal conditions")
    unit: str = Field("", description="Physical unit (e.g. 'V', 'deg C')")
    delta: float = Field(..., description="value - baseline")
    z_score: float = Field(..., description="delta / std (|z| >= threshold => significant)")
    significant: bool = Field(..., description="True when |z_score| >= significance_threshold")


class AnomalyEvidenceModel(BaseModel):
    """Structured evidence attached to a flagged telemetry reading."""

    channels: list[ChannelEvidenceModel] = Field(
        ..., description="Per-channel evidence, sorted by |z_score| descending"
    )
    significant_signals: list[str] = Field(
        ..., description="Channel names with |z| >= threshold, most deviant first"
    )
    significance_threshold: float = Field(
        ..., description="The |z| threshold used to flag significant signals"
    )


class TelemetryReading(BaseModel):
    """A single telemetry snapshot from a spacecraft subsystem."""

    spacecraft_id: str = Field(..., description="Unique spacecraft identifier")
    timestamp: datetime = Field(..., description="UTC timestamp of the reading")

    # Core sensor channels – extend as real telemetry channels are defined
    battery_voltage: float = Field(..., description="Battery voltage (V)")
    temperature_c: float = Field(..., description="On-board temperature (°C)")
    attitude_error_deg: float = Field(..., description="Attitude error (degrees)")
    signal_strength_dbm: float = Field(..., description="Downlink signal strength (dBm)")

    # --- Input validation ---

    @field_validator("spacecraft_id")
    @classmethod
    def spacecraft_id_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("spacecraft_id must not be empty")
        return v.strip()

    @field_validator("battery_voltage")
    @classmethod
    def validate_battery_voltage(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("battery_voltage must be a finite number")
        if v < 0 or v > 100:
            raise ValueError("battery_voltage must be between 0 and 100 V")
        return v

    @field_validator("temperature_c")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("temperature_c must be a finite number")
        if v < -273.15 or v > 500:
            raise ValueError("temperature_c must be between -273.15 and 500 °C")
        return v

    @field_validator("attitude_error_deg")
    @classmethod
    def validate_attitude_error(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("attitude_error_deg must be a finite number")
        if v < 0 or v > 360:
            raise ValueError("attitude_error_deg must be between 0 and 360 degrees")
        return v

    @field_validator("signal_strength_dbm")
    @classmethod
    def validate_signal_strength(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("signal_strength_dbm must be a finite number")
        if v < -200 or v > 0:
            raise ValueError("signal_strength_dbm must be between -200 and 0 dBm")
        return v

    model_config = ConfigDict(json_schema_extra={
        "examples": [
            {
                "spacecraft_id": "SC-001",
                "timestamp": "2025-01-15T10:30:00Z",
                "battery_voltage": 28.4,
                "temperature_c": 22.1,
                "attitude_error_deg": 0.05,
                "signal_strength_dbm": -85.0,
            }
        ]
    })


class AnomalyExplanationModel(BaseModel):
    """Structured LLM-generated explanation for a flagged telemetry reading."""

    affected_subsystem: str = Field(
        ...,
        description=(
            "The spacecraft subsystem most likely responsible for the anomaly "
            "(e.g. 'Power System', 'Thermal Control', 'Communications', 'ADCS')."
        ),
    )
    summary: str = Field(
        ...,
        description="One-to-two sentence plain-language description of what is wrong.",
    )
    severity: str = Field(
        ...,
        description="Estimated severity: 'low', 'medium', 'high', or 'critical'.",
    )
    confidence: str = Field(
        ...,
        description="LLM confidence in the diagnosis: 'low', 'medium', or 'high'.",
    )
    recommended_actions: list[str] = Field(
        ...,
        description="Ordered list of recommended operator actions.",
    )


class LlmMetaModel(BaseModel):
    """Metadata about which LLM engine produced the explanation."""

    provider: str = Field(
        ...,
        description=(
            "Engine identifier: 'watsonx' | 'mock' | 'fallback'"
        ),
    )
    display_name: str = Field(
        ...,
        description="Human-readable label shown in the UI.",
    )
    model_id: Optional[str] = Field(
        None,
        description="Model identifier when provider is 'watsonx'.",
    )


class PerformanceMetrics(BaseModel):
    """Timing breakdown for the inference pipeline."""

    preprocessing_ms: float = Field(..., description="Input preprocessing time (ms)")
    inference_ms: float = Field(..., description="Model inference time (ms)")
    evidence_ms: float = Field(0.0, description="Evidence building time (ms)")
    explanation_ms: float = Field(0.0, description="LLM explanation time (ms)")
    total_ms: float = Field(..., description="Total processing time (ms)")


class AnomalyResult(BaseModel):
    """Anomaly detection result returned to the caller."""

    spacecraft_id: str
    timestamp: datetime
    is_anomaly: bool = Field(..., description="True when the reading is flagged")
    anomaly_score: float = Field(
        ..., description="Isolation Forest decision score (lower = more anomalous)"
    )
    flagged_channels: list[str] = Field(
        default_factory=list,
        description="Channels that contributed most to the anomaly flag",
    )
    evidence: Optional[AnomalyEvidenceModel] = Field(
        None,
        description="Structured sensor evidence populated when is_anomaly=True",
    )
    explanation: Optional[AnomalyExplanationModel] = Field(
        None,
        description="LLM-generated structured explanation (populated when is_anomaly=True and LLM is enabled).",
    )
    llm_meta: Optional[LlmMetaModel] = Field(
        None,
        description="Metadata about the explanation engine (populated when explanation is present).",
    )
    # --- New enrichment fields (Phases 3-5, 11) ---
    model_version: Optional[str] = Field(
        None,
        description="Version identifier of the anomaly detection model.",
    )
    anomaly_threshold: Optional[float] = Field(
        None,
        description="Decision threshold used by the model (score < threshold = anomaly).",
    )
    performance: Optional[PerformanceMetrics] = Field(
        None,
        description="Timing breakdown for the inference pipeline.",
    )
