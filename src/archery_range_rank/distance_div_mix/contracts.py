"""Data contracts for distance quota allocation and sliding-window diversification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DiversificationConfig:
    """Parameters governing quota conservation and sliding-window anti-clustering."""

    sliding_window_size: int = 3
    max_consecutive_same_distance: int = 1
    max_consecutive_same_bow: int = 1
    max_window_same_distance: int = 2
    max_window_same_bow: int = 2

    def __post_init__(self) -> None:
        if self.sliding_window_size < 1:
            raise ValueError("sliding_window_size must be >= 1")
        if self.max_consecutive_same_distance < 1:
            raise ValueError("max_consecutive_same_distance must be >= 1")
        if self.max_consecutive_same_bow < 1:
            raise ValueError("max_consecutive_same_bow must be >= 1")


@dataclass(frozen=True)
class QuotaEntry:
    """Per-distance allocation breakdown produced by Decimal largest-remainder method."""

    distance_m: int
    weight: str
    exact_quota: str
    floor_slots: int
    remainder: str
    allocated_slots: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize quota entry to dictionary."""
        return {
            "distance_m": self.distance_m,
            "weight": self.weight,
            "exact_quota": self.exact_quota,
            "floor_slots": self.floor_slots,
            "remainder": self.remainder,
            "allocated_slots": self.allocated_slots,
        }


@dataclass(frozen=True)
class QuotaAllocationReport:
    """Conserved slot quota breakdown across target distances."""

    total_slots: int
    allocated_by_distance: dict[int, int]
    entries: tuple[QuotaEntry, ...]
    conserved: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize quota allocation report."""
        return {
            "total_slots": self.total_slots,
            "allocated_by_distance": {str(k): v for k, v in self.allocated_by_distance.items()},
            "conserved": self.conserved,
            "entries": [e.to_dict() for e in self.entries],
        }


@dataclass(frozen=True)
class DiversifiedLaneSlot:
    """Ranked lane slot emitted after quota allocation and sliding-window diversification."""

    rank_pos: int
    lane_id: str
    distance_m: int
    bow_type: str
    calibrated_prob: float
    raw_logit: float
    quota_bucket_satisfied: bool
    diversity_relaxed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize diversified lane slot."""
        return {
            "rank_pos": self.rank_pos,
            "lane_id": self.lane_id,
            "distance_m": self.distance_m,
            "bow_type": self.bow_type,
            "calibrated_prob": round(self.calibrated_prob, 8),
            "raw_logit": round(self.raw_logit, 6),
            "quota_bucket_satisfied": self.quota_bucket_satisfied,
            "diversity_relaxed": self.diversity_relaxed,
        }


@dataclass(frozen=True)
class DiversifiedRankingResult:
    """Result of distance-quota and sliding-window diversification."""

    selected_lanes: tuple[DiversifiedLaneSlot, ...]
    quota_report: QuotaAllocationReport
    achieved_by_distance: dict[int, int]
    consecutive_distance_violations: int
    consecutive_bow_violations: int
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize diversification summary."""
        return {
            "selected_lanes": [slot.to_dict() for slot in self.selected_lanes],
            "quota_report": self.quota_report.to_dict(),
            "achieved_by_distance": {str(k): v for k, v in self.achieved_by_distance.items()},
            "consecutive_distance_violations": self.consecutive_distance_violations,
            "consecutive_bow_violations": self.consecutive_bow_violations,
            "diagnostics": list(self.diagnostics),
        }
