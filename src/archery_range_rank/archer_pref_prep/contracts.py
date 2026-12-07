"""Data contracts for archer preference sanitization and fallback normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

SUPPORTED_BOW_TYPES: tuple[str, ...] = ("recurve", "compound", "barebow")
SUPPORTED_DISTANCES_M: tuple[int, ...] = (10, 18, 30, 50)
DEFAULT_DISTANCE_BY_BOW: dict[str, int] = {
    "recurve": 18,
    "compound": 50,
    "barebow": 10,
}
DEFAULT_DRAW_WEIGHT_BY_BOW: dict[str, float] = {
    "recurve": 32.0,
    "compound": 52.0,
    "barebow": 28.0,
}
NULL_SENTINELS: frozenset[str] = frozenset({"", "-", "--", "n/a", "na", "null", "none", "未知", "无"})

BOW_ALIAS_MAP: dict[str, str] = {
    "recurve": "recurve",
    "反曲": "recurve",
    "反曲弓": "recurve",
    "竞技反曲": "recurve",
    "竞技反曲弓": "recurve",
    "olympic_recurve": "recurve",
    "compound": "compound",
    "复合": "compound",
    "复合弓": "compound",
    "滑轮弓": "compound",
    "猎用复合": "compound",
    "barebow": "barebow",
    "光弓": "barebow",
    "传统光弓": "barebow",
    "传统弓": "barebow",
    "长弓": "barebow",
}


@dataclass(frozen=True)
class ArcherPrefDiagnostic:
    """Structured diagnostic event emitted during request sanitization."""

    code: str
    field_name: str
    detail: str
    raw_value: str = ""


@dataclass(frozen=True)
class RawArcherRequest:
    """Raw reservation request accepted from CLI, JSON batch, or HTTP payloads."""

    request_id: str | None = None
    archer_id: str | None = None
    bow_type: str | None = None
    target_distance_m: Any = None
    draw_weight_lbs: Any = None
    preferred_slot_start: str | None = None
    preferred_slot_end: str | None = None
    top_k: Any = 6
    lighting_pref: str | None = None
    experience_tier: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RawArcherRequest":
        """Build a RawArcherRequest from a dictionary payload."""
        return cls(
            request_id=payload.get("request_id"),
            archer_id=payload.get("archer_id"),
            bow_type=payload.get("bow_type"),
            target_distance_m=payload.get("target_distance_m"),
            draw_weight_lbs=payload.get("draw_weight_lbs"),
            preferred_slot_start=payload.get("preferred_slot_start"),
            preferred_slot_end=payload.get("preferred_slot_end"),
            top_k=payload.get("top_k", 6),
            lighting_pref=payload.get("lighting_pref"),
            experience_tier=payload.get("experience_tier"),
        )


@dataclass(frozen=True)
class SanitizedArcherRequest:
    """Validated and normalized archer reservation request ready for downstream scoring."""

    request_id: str
    archer_id: str
    bow_type: str
    is_recognized_bow: bool
    target_distance_m: int
    distance_was_defaulted: bool
    draw_weight_lbs: float
    draw_weight_out_of_range: bool
    slot_start_utc: datetime
    slot_end_utc: datetime
    top_k: int
    lighting_pref: str
    experience_tier: str
    diagnostics: tuple[ArcherPrefDiagnostic, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized request into JSON-friendly structure."""
        return {
            "request_id": self.request_id,
            "archer_id": self.archer_id,
            "bow_type": self.bow_type,
            "is_recognized_bow": self.is_recognized_bow,
            "target_distance_m": self.target_distance_m,
            "distance_was_defaulted": self.distance_was_defaulted,
            "draw_weight_lbs": self.draw_weight_lbs,
            "draw_weight_out_of_range": self.draw_weight_out_of_range,
            "slot_start_utc": self.slot_start_utc.isoformat().replace("+00:00", "Z"),
            "slot_end_utc": self.slot_end_utc.isoformat().replace("+00:00", "Z"),
            "top_k": self.top_k,
            "lighting_pref": self.lighting_pref,
            "experience_tier": self.experience_tier,
            "diagnostics": [
                {
                    "code": d.code,
                    "field_name": d.field_name,
                    "detail": d.detail,
                    "raw_value": d.raw_value,
                }
                for d in self.diagnostics
            ],
        }
