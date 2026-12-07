"""Service logic for archer request cleaning, alias mapping, and safe defaults."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import re
from typing import Any
import unicodedata

from .contracts import (
    BOW_ALIAS_MAP,
    DEFAULT_DISTANCE_BY_BOW,
    DEFAULT_DRAW_WEIGHT_BY_BOW,
    NULL_SENTINELS,
    SUPPORTED_BOW_TYPES,
    SUPPORTED_DISTANCES_M,
    ArcherPrefDiagnostic,
    RawArcherRequest,
    SanitizedArcherRequest,
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_NUMERIC_PREFIX_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_VALID_LIGHTING_PREFS = frozenset({"bright", "balanced", "glare_free"})
_VALID_EXPERIENCE_TIERS = frozenset({"beginner", "club", "competitive"})


def clean_unicode_text(value: Any) -> str:
    """Normalize NFKC full-width forms and strip zero-width control characters."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = _ZERO_WIDTH_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def is_null_sentinel(text: str) -> bool:
    """Return True when cleaned text represents a missing-value sentinel."""
    return text.lower() in NULL_SENTINELS


def parse_utc_datetime(raw_value: str | None, fallback: datetime) -> tuple[datetime, bool]:
    """Parse ISO-8601 timestamp with Z or offset into timezone-aware UTC datetime."""
    cleaned = clean_unicode_text(raw_value)
    if is_null_sentinel(cleaned):
        return fallback, True
    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return fallback, True
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc), False
    return parsed.astimezone(timezone.utc), False


class ArcherPrefPrepService:
    """Validates, normalizes, and supplies fallbacks for archer reservation requests."""

    def __init__(
        self,
        default_reference_utc: datetime | None = None,
        min_draw_weight_lbs: float = 10.0,
        max_draw_weight_lbs: float = 80.0,
    ) -> None:
        self.default_reference_utc = default_reference_utc or datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)
        self.min_draw_weight_lbs = min_draw_weight_lbs
        self.max_draw_weight_lbs = max_draw_weight_lbs

    def normalize_bow_type(
        self, raw_bow: str | None, diagnostics: list[ArcherPrefDiagnostic]
    ) -> tuple[str, bool]:
        """Map bow aliases to canonical bow types or flag unrecognized types."""
        cleaned = clean_unicode_text(raw_bow)
        if is_null_sentinel(cleaned):
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="DEFAULTED_BOW_TYPE",
                    field_name="bow_type",
                    detail="Missing bow_type defaulted to recurve",
                    raw_value=str(raw_bow or ""),
                )
            )
            return "recurve", True

        lookup_key = cleaned.lower().replace(" ", "_")
        mapped = BOW_ALIAS_MAP.get(lookup_key) or BOW_ALIAS_MAP.get(cleaned.lower())
        if mapped is not None:
            if mapped != cleaned:
                diagnostics.append(
                    ArcherPrefDiagnostic(
                        code="ALIAS_MAPPED",
                        field_name="bow_type",
                        detail=f"Mapped bow alias '{cleaned}' to '{mapped}'",
                        raw_value=cleaned,
                    )
                )
            return mapped, True

        diagnostics.append(
            ArcherPrefDiagnostic(
                code="UNRECOGNIZED_BOW_TYPE",
                field_name="bow_type",
                detail=f"Bow type '{cleaned}' is outside supported range equipment",
                raw_value=cleaned,
            )
        )
        return cleaned.lower(), False

    def normalize_distance(
        self, raw_distance: Any, canonical_bow: str, diagnostics: list[ArcherPrefDiagnostic]
    ) -> tuple[int, bool]:
        """Parse distance strings (e.g. '30m', '18米') and snap or default safely."""
        fallback_distance = DEFAULT_DISTANCE_BY_BOW.get(canonical_bow, 18)
        cleaned = clean_unicode_text(raw_distance)
        if is_null_sentinel(cleaned):
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="DEFAULTED_DISTANCE",
                    field_name="target_distance_m",
                    detail=f"Missing target_distance_m defaulted to {fallback_distance}m",
                    raw_value=str(raw_distance or ""),
                )
            )
            return fallback_distance, True

        match = _NUMERIC_PREFIX_RE.search(cleaned)
        if not match:
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="INVALID_DISTANCE_DEFAULTED",
                    field_name="target_distance_m",
                    detail=f"Unparseable distance '{cleaned}' defaulted to {fallback_distance}m",
                    raw_value=cleaned,
                )
            )
            return fallback_distance, True

        numeric_dist = float(match.group(0))
        if numeric_dist <= 0 or numeric_dist > 90:
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="OUT_OF_RANGE_DISTANCE_DEFAULTED",
                    field_name="target_distance_m",
                    detail=f"Unsupported distance {numeric_dist}m defaulted to {fallback_distance}m",
                    raw_value=cleaned,
                )
            )
            return fallback_distance, True

        rounded = int(round(numeric_dist))
        if rounded in SUPPORTED_DISTANCES_M:
            return rounded, False

        snapped = min(SUPPORTED_DISTANCES_M, key=lambda d: (abs(d - numeric_dist), d))
        diagnostics.append(
            ArcherPrefDiagnostic(
                code="SNAPPED_TARGET_DISTANCE",
                field_name="target_distance_m",
                detail=f"Snapped requested distance {numeric_dist}m to nearest standard lane {snapped}m",
                raw_value=cleaned,
            )
        )
        return snapped, False

    def normalize_draw_weight(
        self, raw_weight: Any, canonical_bow: str, diagnostics: list[ArcherPrefDiagnostic]
    ) -> tuple[float, bool]:
        """Parse draw weight in lbs and detect severe out-of-range equipment specs."""
        fallback_weight = DEFAULT_DRAW_WEIGHT_BY_BOW.get(canonical_bow, 32.0)
        cleaned = clean_unicode_text(raw_weight)
        if is_null_sentinel(cleaned):
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="DEFAULTED_DRAW_WEIGHT",
                    field_name="draw_weight_lbs",
                    detail=f"Missing draw_weight_lbs defaulted to {fallback_weight}",
                    raw_value=str(raw_weight or ""),
                )
            )
            return fallback_weight, False

        match = _NUMERIC_PREFIX_RE.search(cleaned)
        if not match:
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="DEFAULTED_DRAW_WEIGHT",
                    field_name="draw_weight_lbs",
                    detail=f"Unparseable draw_weight '{cleaned}' defaulted to {fallback_weight}",
                    raw_value=cleaned,
                )
            )
            return fallback_weight, False

        weight = float(match.group(0))
        if "kg" in cleaned.lower() or "公斤" in cleaned:
            weight = round(weight * 2.20462, 2)
        out_of_range = weight < self.min_draw_weight_lbs or weight > self.max_draw_weight_lbs
        if out_of_range:
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="DRAW_WEIGHT_OUT_OF_RANGE",
                    field_name="draw_weight_lbs",
                    detail=f"Draw weight {weight} lbs outside [{self.min_draw_weight_lbs}, {self.max_draw_weight_lbs}]",
                    raw_value=cleaned,
                )
            )
        return round(weight, 2), out_of_range

    def prepare(self, raw: RawArcherRequest | dict[str, Any]) -> SanitizedArcherRequest:
        """Clean and validate an incoming reservation request."""
        req = RawArcherRequest.from_dict(raw) if isinstance(raw, dict) else raw
        diagnostics: list[ArcherPrefDiagnostic] = []

        archer_id = clean_unicode_text(req.archer_id)
        if is_null_sentinel(archer_id):
            archer_id = "ARCH-GUEST"
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="DEFAULTED_ARCHER_ID",
                    field_name="archer_id",
                    detail="Empty archer_id assigned ARCH-GUEST",
                    raw_value=str(req.archer_id or ""),
                )
            )

        bow_type, is_recognized_bow = self.normalize_bow_type(req.bow_type, diagnostics)
        distance_m, distance_defaulted = self.normalize_distance(
            req.target_distance_m, bow_type if is_recognized_bow else "recurve", diagnostics
        )
        draw_weight, weight_out_of_range = self.normalize_draw_weight(
            req.draw_weight_lbs, bow_type if is_recognized_bow else "recurve", diagnostics
        )

        slot_start, start_defaulted = parse_utc_datetime(req.preferred_slot_start, self.default_reference_utc)
        if start_defaulted:
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="DEFAULTED_SLOT_START",
                    field_name="preferred_slot_start",
                    detail=f"Defaulted slot start to {slot_start.isoformat()}",
                    raw_value=str(req.preferred_slot_start or ""),
                )
            )
        elif req.preferred_slot_start and "+" in clean_unicode_text(req.preferred_slot_start):
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="TIMEZONE_NORMALIZED_UTC",
                    field_name="preferred_slot_start",
                    detail=f"Converted slot start to UTC {slot_start.isoformat()}",
                    raw_value=clean_unicode_text(req.preferred_slot_start),
                )
            )

        fallback_end = slot_start + timedelta(hours=1)
        slot_end, end_defaulted = parse_utc_datetime(req.preferred_slot_end, fallback_end)
        if end_defaulted or slot_end <= slot_start:
            slot_end = fallback_end
            diagnostics.append(
                ArcherPrefDiagnostic(
                    code="DEFAULTED_SLOT_END",
                    field_name="preferred_slot_end",
                    detail=f"Adjusted slot end to 1h window ending {slot_end.isoformat()}",
                    raw_value=str(req.preferred_slot_end or ""),
                )
            )

        try:
            top_k_val = int(clean_unicode_text(req.top_k))
        except (TypeError, ValueError):
            top_k_val = 6
        top_k = max(1, min(20, top_k_val))

        lighting = clean_unicode_text(req.lighting_pref).lower()
        if lighting not in _VALID_LIGHTING_PREFS:
            lighting = "balanced"

        tier = clean_unicode_text(req.experience_tier).lower()
        if tier not in _VALID_EXPERIENCE_TIERS:
            tier = "club"

        req_id = clean_unicode_text(req.request_id)
        if is_null_sentinel(req_id):
            sig = f"{archer_id}|{bow_type}|{distance_m}|{slot_start.isoformat()}"
            req_id = "REQ-" + hashlib.sha256(sig.encode("utf-8")).hexdigest()[:10].upper()

        return SanitizedArcherRequest(
            request_id=req_id,
            archer_id=archer_id,
            bow_type=bow_type,
            is_recognized_bow=is_recognized_bow and (bow_type in SUPPORTED_BOW_TYPES),
            target_distance_m=distance_m,
            distance_was_defaulted=distance_defaulted,
            draw_weight_lbs=draw_weight,
            draw_weight_out_of_range=weight_out_of_range,
            slot_start_utc=slot_start,
            slot_end_utc=slot_end,
            top_k=top_k,
            lighting_pref=lighting,
            experience_tier=tier,
            diagnostics=tuple(diagnostics),
        )
