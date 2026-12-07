"""Contracts for Welford online feature normalization on archery lanes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FEATURE_KEYS: tuple[str, ...] = (
    "lux_level",
    "wind_baffle_score",
    "avg_ring_score",
    "target_butt_wear",
)


@dataclass(frozen=True)
class LaneTelemetry:
    """Raw physical and historical performance attributes of an archery lane."""

    lane_id: str
    distance_m: int
    primary_bow: str
    allowed_bows: tuple[str, ...]
    lux_level: float
    wind_baffle_score: float
    avg_ring_score: float
    target_butt_wear: float
    zone: str = ""
    butt_replaced_at_utc: str = ""

    def feature_vector(self) -> dict[str, float]:
        """Extract numeric telemetry features as a keyed mapping."""
        return {
            "lux_level": float(self.lux_level),
            "wind_baffle_score": float(self.wind_baffle_score),
            "avg_ring_score": float(self.avg_ring_score),
            "target_butt_wear": float(self.target_butt_wear),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LaneTelemetry":
        """Construct LaneTelemetry from seed or API JSON dictionary."""
        return cls(
            lane_id=str(payload["lane_id"]),
            distance_m=int(payload.get("distance_m", 18)),
            primary_bow=str(payload.get("primary_bow", "recurve")),
            allowed_bows=tuple(str(b) for b in payload.get("allowed_bows", ("recurve",))),
            lux_level=float(payload.get("lux_level", 750.0)),
            wind_baffle_score=float(payload.get("wind_baffle_score", 85.0)),
            avg_ring_score=float(payload.get("avg_ring_score", 8.5)),
            target_butt_wear=float(payload.get("target_butt_wear", 0.2)),
            zone=str(payload.get("zone", "")),
            butt_replaced_at_utc=str(payload.get("butt_replaced_at_utc", "")),
        )


@dataclass(frozen=True)
class WelfordChannelStats:
    """Running Welford summary statistics for one numeric feature channel."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    stddev: float
    is_zero_variance: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert channel statistics into JSON-serializable dictionary."""
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": round(self.mean, 8),
            "m2": round(self.m2, 10),
            "variance": round(self.variance, 10),
            "stddev": round(self.stddev, 8),
            "is_zero_variance": self.is_zero_variance,
        }


@dataclass(frozen=True)
class WelfordFeatureProfile:
    """Frozen catalog statistics across all lane telemetry channels."""

    channels: dict[str, WelfordChannelStats]
    eps: float
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize full feature profile."""
        return {
            "eps": self.eps,
            "diagnostics": list(self.diagnostics),
            "channels": {k: v.to_dict() for k, v in self.channels.items()},
        }


@dataclass(frozen=True)
class NormalizedLaneFeatures:
    """Standardized z-score telemetry values and composite quality score for a lane."""

    lane_id: str
    distance_m: int
    primary_bow: str
    allowed_bows: tuple[str, ...]
    z_scores: dict[str, float]
    composite_quality: float
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized lane feature record."""
        return {
            "lane_id": self.lane_id,
            "distance_m": self.distance_m,
            "primary_bow": self.primary_bow,
            "allowed_bows": list(self.allowed_bows),
            "z_scores": {k: round(v, 6) for k, v in self.z_scores.items()},
            "composite_quality": round(self.composite_quality, 6),
            "diagnostics": list(self.diagnostics),
        }
