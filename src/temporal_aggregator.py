"""
Temporal aggregation for scoreboard OCR observations.

OCR runs independently on every sampled video frame, so a single
frame can misread a cell (motion blur, an "OPEN"/"STRIKE" overlay
animation, a compression artifact, etc). Rather than trust any one
frame, this module keeps a short sliding window of recent readings
per scoreboard field and only reports a value once it wins a
confidence-weighted vote inside that window -- and only reports it
again if the value actually changes.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional


# ============================================================
# Observation
# ============================================================


@dataclass
class OCRObservation:
    """A single OCR reading for one scoreboard field on one frame."""

    field_name: str
    frame_number: int
    timestamp_seconds: float
    raw_text: str
    normalized_text: str
    confidence: float
    validation_status: str = "VALID"
    field_type: Optional[str] = None


# ============================================================
# Stable value
# ============================================================


@dataclass
class StableValue:
    """A scoreboard field value confirmed stable across frames."""

    field_name: str
    value: str
    frame_number: int
    timestamp_seconds: float
    confidence: float

    def to_dict(self) -> dict:
        """Convert to a JSON/CSV friendly dictionary."""

        return {
            "field_name": self.field_name,
            "value": self.value,
            "frame_number": self.frame_number,
            "timestamp_seconds": round(self.timestamp_seconds, 3),
            "confidence": round(self.confidence, 4),
        }


# ============================================================
# Aggregator
# ============================================================


class TemporalAggregator:
    """
    Smooth per-frame OCR readings into stable per-field values.

    For every scoreboard field, the aggregator keeps the last
    ``stability_window`` valid observations. Once that window is
    full, the value with the highest accumulated confidence inside
    it is treated as the field's current winner. ``add_observation``
    only returns a StableValue the moment the winner actually
    changes -- repeated confirmations of an already-stable value are
    not reported twice, so callers can use the return value as a
    "new stable reading" event stream.
    """

    def __init__(
        self,
        min_confidence: float = 0.50,
        stability_window: int = 3,
        required_vote_ratio: float = 0.50,
    ) -> None:

        if stability_window < 1:
            raise ValueError(
                "stability_window must be >= 1."
            )

        self.min_confidence = min_confidence
        self.stability_window = stability_window
        self.required_vote_ratio = required_vote_ratio

        self._windows: Dict[str, Deque[OCRObservation]] = defaultdict(
            lambda: deque(maxlen=self.stability_window)
        )

        self._stable: Dict[str, StableValue] = {}

    # ========================================================
    # Ingest
    # ========================================================

    def add_observation(
        self,
        observation: OCRObservation,
    ) -> Optional[StableValue]:
        """
        Register one OCR observation.

        Returns a StableValue only when this observation causes the
        field's stable value to change (including the first time a
        field becomes stable). Returns None otherwise -- including
        when the observation is filtered out (invalid, empty, or
        below the confidence floor) or simply reconfirms the
        existing stable value.
        """

        if observation.validation_status != "VALID":
            return None

        if not observation.normalized_text:
            return None

        if observation.confidence < self.min_confidence:
            return None

        window = self._windows[observation.field_name]
        window.append(observation)

        if len(window) < self.stability_window:
            return None

        return self._evaluate_window(
            observation.field_name,
            window,
        )

    # ========================================================
    # Voting
    # ========================================================

    def _evaluate_window(
        self,
        field_name: str,
        window: Deque[OCRObservation],
    ) -> Optional[StableValue]:
        """Run the confidence-weighted vote for one field's window."""

        confidence_votes: Dict[str, float] = defaultdict(float)
        vote_counts: Dict[str, int] = defaultdict(int)

        for item in window:
            confidence_votes[item.normalized_text] += item.confidence
            vote_counts[item.normalized_text] += 1

        total_confidence = sum(confidence_votes.values())

        if total_confidence <= 0:
            return None

        winning_value = max(
            confidence_votes,
            key=confidence_votes.get,
        )

        vote_ratio = (
            confidence_votes[winning_value] / total_confidence
        )

        if vote_ratio < self.required_vote_ratio:
            return None

        latest_matching = None

        for item in window:
            if item.normalized_text == winning_value:
                latest_matching = item

        winning_confidence = (
            confidence_votes[winning_value]
            / vote_counts[winning_value]
        )

        new_stable = StableValue(
            field_name=field_name,
            value=winning_value,
            frame_number=latest_matching.frame_number,
            timestamp_seconds=latest_matching.timestamp_seconds,
            confidence=winning_confidence,
        )

        previous = self._stable.get(field_name)

        self._stable[field_name] = new_stable

        if previous is not None and previous.value == winning_value:
            return None

        return new_stable

    # ========================================================
    # Queries
    # ========================================================

    def get_current_value(
        self,
        field_name: str,
    ) -> Optional[str]:
        """Return the current stable value for a field, or None."""

        stable = self._stable.get(field_name)

        return stable.value if stable is not None else None

    def get_current_stable(
        self,
        field_name: str,
    ) -> Optional[StableValue]:
        """Return the full StableValue record for a field, or None."""

        return self._stable.get(field_name)

    def get_current_stable_dict(self) -> Dict[str, dict]:
        """Return every field's current stable value as a dict."""

        return {
            field_name: stable.to_dict()
            for field_name, stable in self._stable.items()
        }
