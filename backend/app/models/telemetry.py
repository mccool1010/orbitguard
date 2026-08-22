"""
Pydantic schemas for telemetry request / response payloads.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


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

    class Config:
        json_schema_extra = {
            "example": {
                "spacecraft_id": "SC-001",
                "timestamp": "2025-01-15T10:30:00Z",
                "battery_voltage": 28.4,
                "temperature_c": 22.1,
                "attitude_error_deg": 0.05,
                "signal_strength_dbm": -85.0,
            }
        }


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
