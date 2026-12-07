"""Data contracts for lane match scoring, temperature calibration, and OOD rejection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from archery_range_rank.bow_welford_norm.contracts import NormalizedLaneFeatures


@dataclass(frozen=True)
class RankerConfig:
    """Configuration snapshot controlling temperature scaling and OOD thresholds."""

    config_hash: str
    temperature: float = 1.45
    ood_energy_threshold: float = -1.8
    max_raw_logit: float = 500.0
    min_evidence_logit: float = -2.0
    supported_bows: tuple[str, ...] = ("recurve", "compound", "barebow")

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        if self.max_raw_logit <= 0.0:
            raise ValueError("max_raw_logit must be strictly positive")


@dataclass(frozen=True)
class BatchLaneSlot:
    """Candidate slot within a possibly padded batch inference item."""

    lane_features: NormalizedLaneFeatures | None
    is_padding: bool = False
    raw_logit_override: float | None = None


@dataclass(frozen=True)
class LaneScoreRecord:
    """Calibrated match probability and raw score for a single candidate lane."""

    lane_id: str
    distance_m: int
    bow_type: str
    raw_logit: float
    calibrated_prob: float
    bow_compatible: bool
    distance_gap_m: int
    composite_quality: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize score record to dictionary."""
        return {
            "lane_id": self.lane_id,
            "distance_m": self.distance_m,
            "bow_type": self.bow_type,
            "raw_logit": round(self.raw_logit, 6),
            "calibrated_prob": round(self.calibrated_prob, 8),
            "bow_compatible": self.bow_compatible,
            "distance_gap_m": self.distance_gap_m,
            "composite_quality": round(self.composite_quality, 6),
        }


@dataclass(frozen=True)
class LaneMatchRequestResult:
    """Ranked candidate list with Helmholtz free energy and OOD gate status."""

    request_id: str
    config_hash: str
    free_energy: float
    is_ood: bool
    rejection_reason: str
    temperature: float
    scores: tuple[LaneScoreRecord, ...]
    cache_hit: bool = False
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize request ranking output."""
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "free_energy": round(self.free_energy, 6),
            "is_ood": self.is_ood,
            "rejection_reason": self.rejection_reason,
            "temperature": self.temperature,
            "cache_hit": self.cache_hit,
            "diagnostics": list(self.diagnostics),
            "scores": [item.to_dict() for item in self.scores],
        }
