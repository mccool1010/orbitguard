"""
LLM explanation service for OrbitGuard.

Architecture
------------
The Isolation Forest detector remains solely responsible for the anomaly
decision.  This module is called *after* detection to produce a structured,
human-readable explanation of the evidence.

                 ┌─────────────┐   evidence   ┌──────────────────┐
  AnomalyResult ─►  LLMService ├─────────────►│  IBM watsonx.ai  │
   (is_anomaly)  └─────────────┘              └──────────────────┘
                                                      │ JSON
                                               AnomalyExplanation

Public API
----------
    AnomalyExplanation          – frozen dataclass returned by every implementation
    build_prompt(evidence)      – pure function: evidence → prompt string (testable)
    BaseLLMService              – abstract base; one method: explain(evidence)
    WatsonxLLMService           – real implementation (requires IBM_WATSONX_API_KEY)
    MockLLMService              – deterministic stand-in; safe for tests and offline use

Usage
-----
    from backend.app.services.llm_service import WatsonxLLMService, MockLLMService
    from backend.app.config import settings

    service = WatsonxLLMService.from_settings() if settings.llm_enabled else MockLLMService()
    explanation = service.explain(evidence)
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ibm_watsonx_ai import APIClient  # type: ignore[import]

from ml.evidence.builder import AnomalyEvidence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnomalyExplanation:
    """
    Structured explanation produced by the LLM for a single anomaly event.

    Attributes
    ----------
    affected_subsystem
        The spacecraft subsystem most likely responsible
        (e.g. "Power System", "Thermal Control", "Communications", "ADCS").
    summary
        One-to-two sentence plain-language description of what is wrong.
    severity
        Estimated severity: "low" | "medium" | "high" | "critical".
    confidence
        LLM confidence in the diagnosis: "low" | "medium" | "high".
    recommended_actions
        Ordered list of concrete operator actions.
    """
    affected_subsystem: str
    summary: str
    severity: str
    confidence: str
    recommended_actions: list[str]

    # Valid enum values — used for validation and mock generation
    SEVERITY_LEVELS: tuple[str, ...] = ("low", "medium", "high", "critical")
    CONFIDENCE_LEVELS: tuple[str, ...] = ("low", "medium", "high")


# ---------------------------------------------------------------------------
# Prompt builder  (pure function — no I/O, fully testable)
# ---------------------------------------------------------------------------

# Channel names → human-readable subsystem names used in the prompt
_SUBSYSTEM_MAP: dict[str, str] = {
    "battery_voltage":     "Power System",
    "temperature_c":       "Thermal Control",
    "attitude_error_deg":  "Attitude Determination and Control (ADCS)",
    "signal_strength_dbm": "Communications",
}


def build_prompt(evidence: AnomalyEvidence) -> str:
    """
    Construct a prompt string from structured anomaly evidence.

    The prompt instructs the LLM to respond with a single JSON object whose
    keys match AnomalyExplanation exactly, so parsing requires no extra logic.

    Parameters
    ----------
    evidence : AnomalyEvidence produced by EvidenceBuilder.build()

    Returns
    -------
    A ready-to-send prompt string.
    """
    # Build a readable sensor table
    rows: list[str] = []
    for ch in evidence.channels:
        direction = "above" if ch.delta > 0 else "below"
        flag = " [SIGNIFICANT]" if ch.significant else ""
        rows.append(
            f"  - {ch.channel}: {ch.value:.4f} {ch.unit} "
            f"(baseline {ch.baseline:.4f}, {abs(ch.delta):.4f} {ch.unit} {direction} normal, "
            f"z={ch.z_score:+.2f}){flag}"
        )
    sensor_table = "\n".join(rows)

    significant = evidence.significant_signals
    sig_text = (
        f"Significantly deviant channels (|z| >= {evidence.significance_threshold}): "
        + ", ".join(significant)
        if significant
        else "No single channel exceeds the significance threshold individually."
    )

    prompt = f"""You are an expert spacecraft telemetry analyst for the OrbitGuard system.
The onboard anomaly detector has flagged the following telemetry reading as anomalous.
Your task is to diagnose the most likely fault and advise the ground operations team.

SENSOR READINGS
{sensor_table}

{sig_text}

Based on this evidence, respond with a single JSON object and no other text.
The JSON must have exactly these keys:

{{
  "affected_subsystem": "<subsystem name, e.g. Power System | Thermal Control | Communications | ADCS>",
  "summary": "<1-2 sentences describing what is wrong and why>",
  "severity": "<one of: low | medium | high | critical>",
  "confidence": "<one of: low | medium | high>",
  "recommended_actions": ["<action 1>", "<action 2>", ...]
}}

Rules:
- Base your diagnosis solely on the sensor evidence above.
- Do not invent sensor values or reference information not in the evidence.
- Severity reflects potential impact on the mission.
- Confidence reflects how clearly the evidence points to one cause.
- recommended_actions must be concrete and ordered by priority.

JSON response:"""

    return prompt


# ---------------------------------------------------------------------------
# Service interface
# ---------------------------------------------------------------------------

# Sentinel prefix written by _fallback_explanation so callers can detect it.
FALLBACK_PREFIX = "[LLM unavailable — deterministic fallback] "


class BaseLLMService(ABC):
    """Abstract base — one method to implement."""

    @property
    def provider(self) -> str:
        """Engine identifier: 'watsonx' | 'mock' | 'fallback'."""
        return "mock"

    @property
    def model_id(self) -> Optional[str]:
        """Model identifier (only meaningful for WatsonxLLMService)."""
        return None

    @abstractmethod
    def explain(self, evidence: AnomalyEvidence) -> AnomalyExplanation:
        """
        Generate a structured explanation for an anomaly from its evidence.

        Parameters
        ----------
        evidence : AnomalyEvidence from EvidenceBuilder

        Returns
        -------
        AnomalyExplanation dataclass.  Must never raise; return a
        fallback explanation if the underlying call fails.
        """


# ---------------------------------------------------------------------------
# Watsonx implementation
# ---------------------------------------------------------------------------

class WatsonxLLMService(BaseLLMService):
    """
    Calls IBM watsonx.ai to generate anomaly explanations.

    Requires the ``ibm-watsonx-ai`` package (add to requirements when enabling):
        pip install ibm-watsonx-ai

    Parameters
    ----------
    api_key       IBM Cloud API key.
    project_id    watsonx project GUID.
    url           watsonx endpoint URL.
    model_id      Foundation model ID (default: ibm/granite-3-3-8b-instruct).
    max_new_tokens Maximum tokens to generate.
    """

    def __init__(
        self,
        api_key: str,
        project_id: str,
        url: str,
        model_id: str = "ibm/granite-3-3-8b-instruct",
        max_new_tokens: int = 512,
    ) -> None:
        self._api_key    = api_key
        self._project_id = project_id
        self._url        = url
        self._model_id   = model_id
        self._max_tokens = max_new_tokens
        self._client: Optional[APIClient] = None  # lazy-init on first call

    @classmethod
    def from_settings(cls) -> "WatsonxLLMService":
        """Construct from the application Settings object."""
        from backend.app.config import settings  # local import avoids circular dep
        return cls(
            api_key=settings.watsonx_api_key,
            project_id=settings.watsonx_project_id,
            url=settings.watsonx_url,
            model_id=settings.watsonx_model_id,
        )

    @property
    def provider(self) -> str:
        return "watsonx"

    @property
    def model_id(self) -> Optional[str]:
        return self._model_id

    def explain(self, evidence: AnomalyEvidence) -> AnomalyExplanation:
        """Call watsonx.ai and parse the JSON response."""
        prompt = build_prompt(evidence)
        try:
            raw_text = self._call_api(prompt)
            return _parse_response(raw_text, evidence)
        except Exception as exc:
            logger.error("WatsonxLLMService.explain failed: %s", exc)
            return _fallback_explanation(evidence)

    def _call_api(self, prompt: str) -> str:
        """Send prompt to watsonx and return raw text response."""
        # Lazy import so the package is only required when LLM is enabled
        from ibm_watsonx_ai import APIClient, Credentials          # type: ignore[import]
        from ibm_watsonx_ai.foundation_models import ModelInference  # type: ignore[import]

        if self._client is None:
            self._client = APIClient(
                Credentials(api_key=self._api_key, url=self._url)
            )

        model = ModelInference(
            model_id=self._model_id,
            api_client=self._client,
            project_id=self._project_id,
        )
        response = model.chat(
    messages=[
        {
            "role": "user",
            "content": prompt,
        }
    ],
    params={
        "max_tokens": self._max_tokens,
        "temperature": 0.0,
    },
) 
        return response["choices"][0]["message"]["content"] # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Mock implementation (deterministic, no I/O)
# ---------------------------------------------------------------------------

# Channel → (subsystem, severity hint, actions)
_MOCK_RULES: dict[str, tuple[str, str, list[str]]] = {
    "battery_voltage": (
        "Power System",
        "high",
        [
            "Check solar panel output and shadowing conditions.",
            "Inspect battery cell health via housekeeping telemetry.",
            "Reduce non-essential load to conserve bus power.",
            "Prepare for potential safe-mode entry if voltage continues falling.",
        ],
    ),
    "temperature_c": (
        "Thermal Control",
        "medium",
        [
            "Verify heater circuit continuity and duty cycle.",
            "Check eclipse prediction accuracy vs actual shadow entry.",
            "Monitor temperature trend for next 15 minutes.",
            "Activate backup heater if primary remains unresponsive.",
        ],
    ),
    "signal_strength_dbm": (
        "Communications",
        "high",
        [
            "Verify ground-station antenna pointing and elevation angle.",
            "Check on-board transmitter power and antenna switch state.",
            "Attempt contact via backup frequency or alternate ground station.",
            "Review last known attitude for potential antenna blockage.",
        ],
    ),
    "attitude_error_deg": (
        "Attitude Determination and Control (ADCS)",
        "medium",
        [
            "Inspect reaction wheel speeds and torque commands.",
            "Check star-tracker and sun-sensor data for reference loss.",
            "Upload corrective attitude manoeuvre command sequence.",
            "Monitor for SEU indicators in ACS register checksums.",
        ],
    ),
}

_DEFAULT_RULES: tuple[str, str, list[str]] = (
    "Unknown Subsystem",
    "medium",
    [
        "Review all telemetry channels for correlated anomalies.",
        "Cross-check against recent command history.",
        "Escalate to spacecraft system engineer for detailed review.",
    ],
)


class MockLLMService(BaseLLMService):
    """
    Deterministic mock LLM service for tests and offline development.

    Derives the explanation from the evidence using a static lookup table —
    no network calls, no randomness.  The most significantly deviant channel
    determines the subsystem and recommended actions.
    """

    @property
    def provider(self) -> str:
        return "mock"

    def explain(self, evidence: AnomalyEvidence) -> AnomalyExplanation:
        # Most deviant channel is first (sorted by |z| descending)
        top_channel = (
            evidence.significant_signals[0]
            if evidence.significant_signals
            else (evidence.channels[0].channel if evidence.channels else "")
        )
        subsystem, severity, actions = _MOCK_RULES.get(top_channel, _DEFAULT_RULES)

        # Confidence: high if top channel is very deviant, medium if moderate
        top_ch_ev = evidence.get_channel(top_channel)
        if top_ch_ev and abs(top_ch_ev.z_score) >= 5.0:
            confidence = "high"
        elif top_ch_ev and abs(top_ch_ev.z_score) >= 2.0:
            confidence = "medium"
        else:
            confidence = "low"

        # Build a concise summary from the evidence
        sig = evidence.significant_signals
        if sig:
            channel_list = " and ".join(sig[:2])
            summary = (
                f"Anomalous readings detected on {channel_list}. "
                f"The {subsystem} subsystem shows out-of-nominal behaviour "
                f"requiring operator attention."
            )
        else:
            summary = (
                "The combined sensor pattern is outside the normal operating envelope. "
                f"Review {subsystem} subsystem telemetry for developing fault."
            )

        return AnomalyExplanation(
            affected_subsystem=subsystem,
            summary=summary,
            severity=severity,
            confidence=confidence,
            recommended_actions=actions,
        )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _parse_response(raw: str, evidence: AnomalyEvidence) -> AnomalyExplanation:
    """
    Extract a JSON object from the LLM response and validate its fields.
    Falls back to _fallback_explanation on any parse or validation error.
    """
    try:
        # Strip any prose before/after the JSON block
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError("No JSON object found in response.")
        obj = json.loads(raw[start:end])

        severity   = obj.get("severity",   "medium").lower()
        confidence = obj.get("confidence", "medium").lower()

        # Coerce to valid enum values
        if severity not in AnomalyExplanation.SEVERITY_LEVELS:
            severity = "medium"
        if confidence not in AnomalyExplanation.CONFIDENCE_LEVELS:
            confidence = "medium"

        actions = obj.get("recommended_actions", [])
        if not isinstance(actions, list):
            actions = [str(actions)]

        return AnomalyExplanation(
            affected_subsystem=str(obj.get("affected_subsystem", "Unknown")),
            summary=str(obj.get("summary", "")),
            severity=severity,
            confidence=confidence,
            recommended_actions=actions,
        )
    except Exception as exc:
        logger.warning("Failed to parse LLM response: %s", exc)
        return _fallback_explanation(evidence)


def _fallback_explanation(evidence: AnomalyEvidence) -> AnomalyExplanation:
    """Return a safe, evidence-derived explanation when the LLM call fails."""
    mock = MockLLMService()
    result = mock.explain(evidence)
    # Tag it with FALLBACK_PREFIX so callers can detect the fallback path
    return AnomalyExplanation(
        affected_subsystem=result.affected_subsystem,
        summary=FALLBACK_PREFIX + result.summary,
        severity=result.severity,
        confidence="low",
        recommended_actions=result.recommended_actions,
    )
