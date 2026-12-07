"""Data contracts for maintenance window exclusion and time-decay reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class MaintenanceWindow:
    """Half-open [start_utc, end_utc) lane maintenance or calibration block."""

    lane_id: str
    window_id: str
    start_utc: datetime
    end_utc: datetime
    reason: str = ""

    def __post_init__(self) -> None:
        if self.start_utc >= self.end_utc:
            raise ValueError(f"MaintenanceWindow {self.window_id} requires start_utc < end_utc")

    def to_dict(self) -> dict[str, Any]:
        """Serialize maintenance window."""
        return {
            "lane_id": self.lane_id,
            "window_id": self.window_id,
            "start_utc": self.start_utc.isoformat().replace("+00:00", "Z"),
            "end_utc": self.end_utc.isoformat().replace("+00:00", "Z"),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MaintRerankConfig:
    """Policy parameters for maintenance guard and freshness/peak-hour weighting."""

    config_hash: str
    peak_hours_utc: tuple[int, ...] = (10, 11, 12, 13, 18, 19, 20)
    peak_hour_boost: float = 0.18
    freshness_decay_lambda: float = 0.015
    overtime_guard_minutes: int = 0


@dataclass(frozen=True)
class BlockedMaintenanceLane:
    """Record of a lane excluded because its window overlaps [slot_start, slot_end)."""

    lane_id: str
    window_id: str
    window_start_utc: str
    window_end_utc: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize blocked lane record."""
        return {
            "lane_id": self.lane_id,
            "window_id": self.window_id,
            "window_start_utc": self.window_start_utc,
            "window_end_utc": self.window_end_utc,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RerankedLaneItem:
    """Available lane after maintenance filtering and freshness/peak weighting."""

    final_rank: int
    lane_id: str
    distance_m: int
    bow_type: str
    base_prob: float
    freshness_factor: float
    peak_boost: float
    final_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize reranked lane item."""
        return {
            "final_rank": self.final_rank,
            "lane_id": self.lane_id,
            "distance_m": self.distance_m,
            "bow_type": self.bow_type,
            "base_prob": round(self.base_prob, 8),
            "freshness_factor": round(self.freshness_factor, 6),
            "peak_boost": round(self.peak_boost, 6),
            "final_score": round(self.final_score, 8),
        }


@dataclass(frozen=True)
class MaintRerankResult:
    """Output of maintenance window filtering and temporal reranking."""

    request_id: str
    config_hash: str
    slot_start_utc: str
    slot_end_utc: str
    is_peak_slot: bool
    available_lanes: tuple[RerankedLaneItem, ...]
    blocked_lanes: tuple[BlockedMaintenanceLane, ...]
    window_overlaps_detected: tuple[str, ...] = field(default_factory=tuple)
    cache_hit: bool = False
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize maintenance reranking output."""
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "slot_start_utc": self.slot_start_utc,
            "slot_end_utc": self.slot_end_utc,
            "is_peak_slot": self.is_peak_slot,
            "available_lanes": [item.to_dict() for item in self.available_lanes],
            "blocked_lanes": [blk.to_dict() for blk in self.blocked_lanes],
            "window_overlaps_detected": list(self.window_overlaps_detected),
            "cache_hit": self.cache_hit,
            "diagnostics": list(self.diagnostics),
        }
