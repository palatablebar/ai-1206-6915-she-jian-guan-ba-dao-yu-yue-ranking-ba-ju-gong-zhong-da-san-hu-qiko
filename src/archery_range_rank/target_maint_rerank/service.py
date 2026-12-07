"""Strict half-open maintenance window filtering and peak-hour freshness reranking service."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import math
from typing import Mapping, Sequence

from archery_range_rank.distance_div_mix.contracts import DiversifiedLaneSlot

from .contracts import (
    BlockedMaintenanceLane,
    MaintRerankConfig,
    MaintRerankResult,
    MaintenanceWindow,
    RerankedLaneItem,
)


def parse_utc_iso(ts_str: str) -> datetime:
    """Parse ISO-8601 timestamp string and normalize to UTC."""
    text = ts_str.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def overlaps_half_open(
    start_a: datetime,
    end_a: datetime,
    start_b: datetime,
    end_b: datetime,
) -> bool:
    """Return True iff half-open intervals [start_a, end_a) and [start_b, end_b) intersect."""
    return start_a < end_b and start_b < end_a


def contains_half_open_point(
    window_start: datetime,
    window_end: datetime,
    point: datetime,
) -> bool:
    """Return True iff point lies inside half-open [window_start, window_end)."""
    return window_start <= point < window_end


class TargetMaintRerankService:
    """Excludes lanes overlapping half-open maintenance blocks and applies freshness boost."""

    def __init__(self, config: MaintRerankConfig | None = None) -> None:
        self.config = config or MaintRerankConfig(config_hash="default-v1")
        self._cache: dict[tuple[str, str], MaintRerankResult] = {}
        self.invalidation_count: int = 0
        self.last_invalidation_reason: str = ""

    def invalidate_for_config(self, new_config: MaintRerankConfig | str, reason: str = "policy_update") -> int:
        """Clear stale cached rerank entries when active policy config_hash changes."""
        if isinstance(new_config, MaintRerankConfig):
            new_hash = new_config.config_hash
            self.config = new_config
        else:
            new_hash = str(new_config)
            self.config = MaintRerankConfig(
                config_hash=new_hash,
                peak_hours_utc=self.config.peak_hours_utc,
                peak_hour_boost=self.config.peak_hour_boost,
                freshness_decay_lambda=self.config.freshness_decay_lambda,
                overtime_guard_minutes=self.config.overtime_guard_minutes,
            )
        stale = [k for k in self._cache if k[0] != new_hash]
        for key in stale:
            del self._cache[key]
        self.invalidation_count += 1
        self.last_invalidation_reason = reason
        return len(stale)

    def audit_window_overlaps(self, windows: Sequence[MaintenanceWindow]) -> tuple[str, ...]:
        """Detect overlapping maintenance intervals on the same lane."""
        by_lane: dict[str, list[MaintenanceWindow]] = {}
        for win in windows:
            by_lane.setdefault(win.lane_id, []).append(win)

        overlaps: list[str] = []
        for lane_id, lane_wins in sorted(by_lane.items()):
            ordered = sorted(lane_wins, key=lambda w: (w.start_utc, w.end_utc, w.window_id))
            for idx in range(len(ordered) - 1):
                cur = ordered[idx]
                nxt = ordered[idx + 1]
                # Adjacent [09:00, 10:00) and [10:00, 11:00) do NOT overlap!
                if overlaps_half_open(cur.start_utc, cur.end_utc, nxt.start_utc, nxt.end_utc):
                    overlaps.append(f"{lane_id}:{cur.window_id}<->{nxt.window_id}")
        return tuple(overlaps)

    def _freshness_factor(
        self,
        butt_replaced_at_utc: str | None,
        slot_start_utc: datetime,
    ) -> float:
        """Compute exponential target-butt freshness weight in (0, 1]."""
        if not butt_replaced_at_utc:
            return 0.90
        try:
            replaced_dt = parse_utc_iso(butt_replaced_at_utc)
        except ValueError:
            return 0.90
        age_hours = max(0.0, (slot_start_utc - replaced_dt).total_seconds() / 3600.0)
        return math.exp(-self.config.freshness_decay_lambda * age_hours)

    def _cache_signature(
        self,
        request_id: str,
        lanes: Sequence[DiversifiedLaneSlot],
        slot_start_utc: datetime,
        slot_end_utc: datetime,
        windows: Sequence[MaintenanceWindow],
    ) -> str:
        lane_part = ",".join(f"{l.lane_id}:{l.calibrated_prob:.6f}" for l in lanes)
        win_part = ",".join(
            f"{w.lane_id}:{w.window_id}:{w.start_utc.isoformat()}-{w.end_utc.isoformat()}"
            for w in sorted(windows, key=lambda x: (x.lane_id, x.start_utc, x.window_id))
        )
        raw = f"{request_id}|{slot_start_utc.isoformat()}|{slot_end_utc.isoformat()}|{lane_part}|{win_part}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def rerank(
        self,
        request_id: str,
        diversified_lanes: Sequence[DiversifiedLaneSlot],
        slot_start_utc: datetime,
        slot_end_utc: datetime,
        windows: Sequence[MaintenanceWindow],
        butt_replaced_by_lane: Mapping[str, str] | None = None,
        use_cache: bool = True,
    ) -> MaintRerankResult:
        """Filter out lanes overlapping [maint_start, maint_end) and apply temporal boost."""
        sig = self._cache_signature(request_id, diversified_lanes, slot_start_utc, slot_end_utc, windows)
        cache_key = (self.config.config_hash, sig)
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return MaintRerankResult(
                request_id=cached.request_id,
                config_hash=cached.config_hash,
                slot_start_utc=cached.slot_start_utc,
                slot_end_utc=cached.slot_end_utc,
                is_peak_slot=cached.is_peak_slot,
                available_lanes=cached.available_lanes,
                blocked_lanes=cached.blocked_lanes,
                window_overlaps_detected=cached.window_overlaps_detected,
                cache_hit=True,
                diagnostics=cached.diagnostics,
            )

        guard_delta = timedelta(minutes=max(0, self.config.overtime_guard_minutes))
        windows_by_lane: dict[str, list[MaintenanceWindow]] = {}
        for win in windows:
            windows_by_lane.setdefault(win.lane_id, []).append(win)

        overlaps = self.audit_window_overlaps(windows)
        diags: list[str] = []
        if overlaps:
            diags.append("OVERLAPPING_MAINT_WINDOWS_DETECTED")

        is_peak = slot_start_utc.hour in self.config.peak_hours_utc
        peak_bonus = self.config.peak_hour_boost if is_peak else 0.0
        replaced_map = butt_replaced_by_lane or {}

        blocked: list[BlockedMaintenanceLane] = []
        survivors: list[tuple[DiversifiedLaneSlot, float, float, float]] = []

        for slot in diversified_lanes:
            lane_wins = sorted(
                windows_by_lane.get(slot.lane_id, ()),
                key=lambda w: (w.start_utc, w.end_utc, w.window_id),
            )
            hit_window: MaintenanceWindow | None = None
            for win in lane_wins:
                guarded_end = win.end_utc + guard_delta
                if overlaps_half_open(slot_start_utc, slot_end_utc, win.start_utc, guarded_end):
                    hit_window = win
                    break

            if hit_window is not None:
                blocked.append(
                    BlockedMaintenanceLane(
                        lane_id=slot.lane_id,
                        window_id=hit_window.window_id,
                        window_start_utc=hit_window.start_utc.isoformat().replace("+00:00", "Z"),
                        window_end_utc=hit_window.end_utc.isoformat().replace("+00:00", "Z"),
                        reason=hit_window.reason,
                    )
                )
                continue

            freshness = self._freshness_factor(replaced_map.get(slot.lane_id), slot_start_utc)
            # Combine calibrated match prob with freshness & peak-hour lift
            final_score = slot.calibrated_prob * (0.85 + 0.15 * freshness) + peak_bonus * freshness * slot.calibrated_prob
            survivors.append((slot, freshness, peak_bonus, final_score))

        if blocked:
            diags.append("MAINT_WINDOW_BLOCKED")

        survivors.sort(key=lambda item: (-item[3], item[0].rank_pos, item[0].lane_id))
        reranked = tuple(
            RerankedLaneItem(
                final_rank=idx + 1,
                lane_id=slot.lane_id,
                distance_m=slot.distance_m,
                bow_type=slot.bow_type,
                base_prob=slot.calibrated_prob,
                freshness_factor=freshness,
                peak_boost=p_boost,
                final_score=f_score,
            )
            for idx, (slot, freshness, p_boost, f_score) in enumerate(survivors)
        )

        result = MaintRerankResult(
            request_id=request_id,
            config_hash=self.config.config_hash,
            slot_start_utc=slot_start_utc.isoformat().replace("+00:00", "Z"),
            slot_end_utc=slot_end_utc.isoformat().replace("+00:00", "Z"),
            is_peak_slot=is_peak,
            available_lanes=reranked,
            blocked_lanes=tuple(blocked),
            window_overlaps_detected=overlaps,
            cache_hit=False,
            diagnostics=tuple(sorted(set(diags))),
        )
        if use_cache:
            self._cache[cache_key] = result
        return result

    def cache_size(self) -> int:
        """Return number of cached rerank responses."""
        return len(self._cache)
