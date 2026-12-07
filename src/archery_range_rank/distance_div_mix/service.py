"""Decimal largest-remainder quota allocation and sliding-window distance/bow diversification."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR, getcontext
from typing import Mapping, Sequence

from archery_range_rank.lane_match_ranker.contracts import LaneScoreRecord

from .contracts import (
    DiversificationConfig,
    DiversifiedLaneSlot,
    DiversifiedRankingResult,
    QuotaAllocationReport,
    QuotaEntry,
)


class _FeasibilityBudgetExhausted(Exception):
    """Internal signal raised when the backtracking lineup search exceeds its node budget."""


def allocate_distance_quotas(
    total_slots: int,
    distance_weights: Mapping[int | str, Decimal | str | float | int],
) -> QuotaAllocationReport:
    """Allocate integer slot counts using Decimal largest-remainder (Hamilton) method."""
    if total_slots < 0:
        raise ValueError("total_slots must be non-negative")
    parsed: list[tuple[int, Decimal]] = []
    for key, val in distance_weights.items():
        dist = int(key)
        dec_val = Decimal(str(val))
        if dec_val < 0:
            raise ValueError(f"Negative quota weight for distance {dist}")
        parsed.append((dist, dec_val))
    parsed.sort(key=lambda item: item[0])

    if not parsed:
        return QuotaAllocationReport(
            total_slots=total_slots,
            allocated_by_distance={},
            entries=(),
            conserved=(total_slots == 0),
        )

    weight_sum = sum((w for _, w in parsed), Decimal("0"))
    if weight_sum <= Decimal("0"):
        equal_w = Decimal("1")
        parsed = [(dist, equal_w) for dist, _ in parsed]
        weight_sum = Decimal(len(parsed))

    ctx = getcontext()
    prev_prec = ctx.prec
    ctx.prec = 28
    try:
        raw_rows: list[tuple[int, Decimal, Decimal, int, Decimal]] = []
        floor_sum = 0
        for dist, weight in parsed:
            exact = (Decimal(total_slots) * weight) / weight_sum
            flr = int(exact.to_integral_value(rounding=ROUND_FLOOR))
            rem = exact - Decimal(flr)
            floor_sum += flr
            raw_rows.append((dist, weight, exact, flr, rem))
    finally:
        ctx.prec = prev_prec

    remainder_slots = total_slots - floor_sum
    # Deterministic tie-break: largest remainder, then higher weight, then smaller distance
    ranked_for_extra = sorted(
        raw_rows,
        key=lambda r: (-r[4], -r[1], r[0]),
    )
    extra_map = {dist: 0 for dist, *_ in raw_rows}
    for idx in range(remainder_slots):
        dist = ranked_for_extra[idx % len(ranked_for_extra)][0]
        extra_map[dist] += 1

    allocated: dict[int, int] = {}
    entries: list[QuotaEntry] = []
    for dist, weight, exact, flr, rem in raw_rows:
        final_slots = flr + extra_map[dist]
        allocated[dist] = final_slots
        entries.append(
            QuotaEntry(
                distance_m=dist,
                weight=str(weight.normalize()),
                exact_quota=f"{exact:.6f}",
                floor_slots=flr,
                remainder=f"{rem:.6f}",
                allocated_slots=final_slots,
            )
        )

    conserved = sum(allocated.values()) == total_slots
    if not conserved:
        raise AssertionError("Quota conservation violated in allocate_distance_quotas")

    return QuotaAllocationReport(
        total_slots=total_slots,
        allocated_by_distance=allocated,
        entries=tuple(entries),
        conserved=conserved,
    )


class DistanceDivMixService:
    """Re-orders scored lanes to satisfy conserved distance quotas and sliding-window diversity."""

    #: Upper bound on backtracking nodes explored by the strict feasibility search.
    #: Realistic venue pools finish far below this; the budget only guards against
    #: adversarial combinatorial blow-ups, in which case we degrade deterministically.
    feasibility_node_budget: int = 200_000

    def __init__(self, config: DiversificationConfig | None = None) -> None:
        self.config = config or DiversificationConfig()

    def _violates_window(
        self,
        chosen: Sequence[DiversifiedLaneSlot],
        cand: LaneScoreRecord,
    ) -> bool:
        """Check whether placing cand next breaks consecutive or sliding-window caps."""
        if not chosen:
            return False
        consec_dist = 0
        for prev in reversed(chosen):
            if prev.distance_m == cand.distance_m:
                consec_dist += 1
            else:
                break
        if consec_dist >= self.config.max_consecutive_same_distance:
            return True

        consec_bow = 0
        for prev in reversed(chosen):
            if prev.bow_type == cand.bow_type:
                consec_bow += 1
            else:
                break
        if consec_bow >= self.config.max_consecutive_same_bow:
            return True

        tail = chosen[-(self.config.sliding_window_size - 1) :] if self.config.sliding_window_size > 1 else ()
        dist_in_win = sum(1 for item in tail if item.distance_m == cand.distance_m)
        bow_in_win = sum(1 for item in tail if item.bow_type == cand.bow_type)
        if dist_in_win >= self.config.max_window_same_distance:
            return True
        if bow_in_win >= self.config.max_window_same_bow:
            return True
        return False

    def count_consecutive_violations(self, slots: Sequence[DiversifiedLaneSlot]) -> tuple[int, int]:
        """Count adjacent distance and bow repeats across final ordered slots."""
        dist_violations = 0
        bow_violations = 0
        for idx in range(1, len(slots)):
            if slots[idx].distance_m == slots[idx - 1].distance_m:
                dist_violations += 1
            if slots[idx].bow_type == slots[idx - 1].bow_type:
                bow_violations += 1
        return dist_violations, bow_violations

    def _run_cap_satisfiable(self, remaining_need: Mapping[int, int]) -> bool:
        """Necessary condition: remaining per-distance counts can still be sequenced.

        For a max run length c, a multiset is arrangeable only if the largest count
        does not exceed c * (sum of the other counts + 1). Any valid continuation is
        also a standalone-valid arrangement, so failing this check proves infeasibility.
        """
        cap = self.config.max_consecutive_same_distance
        total = sum(remaining_need.values())
        for need in remaining_need.values():
            if need > cap * (total - need + 1):
                return False
        return True

    def _search_feasible_lineup(
        self,
        pool: Sequence[LaneScoreRecord],
        target_k: int,
        allocated: Mapping[int, int],
    ) -> list[LaneScoreRecord] | None:
        """Backtracking search for a lineup exactly filling quotas and window caps.

        Returns an ordered list of ``target_k`` records when an arrangement satisfying
        every distance quota and every distance/bow sliding-window cap exists; returns
        ``None`` when no such arrangement exists (or the node budget is exceeded).
        Candidates are tried in pool (preference) order so the first solution found is
        the greediest feasible one.
        """
        if target_k == 0:
            return []
        remaining_need: dict[int, int] = {d: q for d, q in allocated.items() if q > 0}
        if sum(remaining_need.values()) != target_k:
            return None
        supply: dict[int, int] = {}
        for cand in pool:
            supply[cand.distance_m] = supply.get(cand.distance_m, 0) + 1
        for dist, need in remaining_need.items():
            if supply.get(dist, 0) < need:
                return None

        chosen: list[LaneScoreRecord] = []
        chosen_slots: list[DiversifiedLaneSlot] = []
        used_ids: set[str] = set()
        nodes = 0

        def dfs() -> bool:
            nonlocal nodes
            if len(chosen) == target_k:
                return True
            nodes += 1
            if nodes > self.feasibility_node_budget:
                raise _FeasibilityBudgetExhausted
            if not self._run_cap_satisfiable(remaining_need):
                return False
            for cand in pool:
                if cand.lane_id in used_ids or remaining_need.get(cand.distance_m, 0) <= 0:
                    continue
                if self._violates_window(chosen_slots, cand):
                    continue
                chosen.append(cand)
                chosen_slots.append(
                    DiversifiedLaneSlot(
                        rank_pos=len(chosen_slots) + 1,
                        lane_id=cand.lane_id,
                        distance_m=cand.distance_m,
                        bow_type=cand.bow_type,
                        calibrated_prob=cand.calibrated_prob,
                        raw_logit=cand.raw_logit,
                        quota_bucket_satisfied=True,
                    )
                )
                used_ids.add(cand.lane_id)
                remaining_need[cand.distance_m] -= 1
                supply[cand.distance_m] -= 1
                if all(remaining_need[d] <= supply.get(d, 0) for d in remaining_need) and dfs():
                    return True
                supply[cand.distance_m] += 1
                remaining_need[cand.distance_m] += 1
                used_ids.discard(cand.lane_id)
                chosen_slots.pop()
                chosen.pop()
            return False

        try:
            if dfs():
                return list(chosen)
        except _FeasibilityBudgetExhausted:
            return None
        return None

    def diversify(
        self,
        candidates: Sequence[LaneScoreRecord],
        top_k: int,
        distance_weights: Mapping[int | str, Decimal | str | float | int],
    ) -> DiversifiedRankingResult:
        """Select and interleave up to top_k lanes respecting quotas and sliding windows.

        A complete backtracking search runs first: whenever an arrangement satisfying
        every distance quota and sliding-window cap exists, it is returned. Only when
        no feasible arrangement exists does the deterministic tiered greedy fallback
        engage, emitting ``DIVERSITY_RELAXED`` / ``QUOTA_SHORTFALL`` diagnostics.
        """
        target_k = max(0, min(top_k, len(candidates)))
        quota_report = allocate_distance_quotas(target_k, distance_weights)
        pool = sorted(candidates, key=lambda r: (-r.calibrated_prob, -r.raw_logit, r.lane_id))

        feasible = self._search_feasible_lineup(pool, target_k, quota_report.allocated_by_distance)
        if feasible is not None:
            chosen_slots = tuple(
                DiversifiedLaneSlot(
                    rank_pos=idx + 1,
                    lane_id=rec.lane_id,
                    distance_m=rec.distance_m,
                    bow_type=rec.bow_type,
                    calibrated_prob=rec.calibrated_prob,
                    raw_logit=rec.raw_logit,
                    quota_bucket_satisfied=True,
                    diversity_relaxed=False,
                )
                for idx, rec in enumerate(feasible)
            )
            achieved: dict[int, int] = {d: 0 for d in quota_report.allocated_by_distance}
            for slot in chosen_slots:
                achieved[slot.distance_m] = achieved.get(slot.distance_m, 0) + 1
            dist_v, bow_v = self.count_consecutive_violations(chosen_slots)
            return DiversifiedRankingResult(
                selected_lanes=chosen_slots,
                quota_report=quota_report,
                achieved_by_distance=achieved,
                consecutive_distance_violations=dist_v,
                consecutive_bow_violations=bow_v,
                diagnostics=(),
            )

        return self._diversify_relaxed(pool, target_k, quota_report)

    def _diversify_relaxed(
        self,
        pool: Sequence[LaneScoreRecord],
        target_k: int,
        quota_report: QuotaAllocationReport,
    ) -> DiversifiedRankingResult:
        """Deterministic tiered greedy fallback used when no fully feasible lineup exists."""
        remaining_quota = dict(quota_report.allocated_by_distance)
        achieved: dict[int, int] = {d: 0 for d in remaining_quota}
        used_ids: set[str] = set()
        chosen: list[DiversifiedLaneSlot] = []
        diags: list[str] = []

        while len(chosen) < target_k:
            remaining = [c for c in pool if c.lane_id not in used_ids]
            if not remaining:
                break

            # Priority 1: fulfills remaining distance quota AND passes sliding-window constraint
            tier1 = [
                c
                for c in remaining
                if remaining_quota.get(c.distance_m, 0) > 0 and not self._violates_window(chosen, c)
            ]
            if tier1:
                picked = tier1[0]
                quota_ok = True
                relaxed = False
            else:
                # Priority 2: passes sliding-window constraint (even if quota bucket is filled)
                tier2 = [c for c in remaining if not self._violates_window(chosen, c)]
                if tier2:
                    picked = tier2[0]
                    quota_ok = remaining_quota.get(picked.distance_m, 0) > 0
                    relaxed = False
                else:
                    # Priority 3: fulfills remaining quota even with relaxed diversity
                    tier3 = [c for c in remaining if remaining_quota.get(c.distance_m, 0) > 0]
                    picked = tier3[0] if tier3 else remaining[0]
                    quota_ok = remaining_quota.get(picked.distance_m, 0) > 0
                    relaxed = True
                    diags.append(f"DIVERSITY_RELAXED:{picked.lane_id}")

            used_ids.add(picked.lane_id)
            if remaining_quota.get(picked.distance_m, 0) > 0:
                remaining_quota[picked.distance_m] -= 1
            achieved[picked.distance_m] = achieved.get(picked.distance_m, 0) + 1
            chosen.append(
                DiversifiedLaneSlot(
                    rank_pos=len(chosen) + 1,
                    lane_id=picked.lane_id,
                    distance_m=picked.distance_m,
                    bow_type=picked.bow_type,
                    calibrated_prob=picked.calibrated_prob,
                    raw_logit=picked.raw_logit,
                    quota_bucket_satisfied=quota_ok,
                    diversity_relaxed=relaxed,
                )
            )

        for dist, rem in sorted(remaining_quota.items()):
            if rem > 0:
                diags.append(f"QUOTA_SHORTFALL:{dist}m:{rem}")

        dist_v, bow_v = self.count_consecutive_violations(chosen)
        return DiversifiedRankingResult(
            selected_lanes=tuple(chosen),
            quota_report=quota_report,
            achieved_by_distance=achieved,
            consecutive_distance_violations=dist_v,
            consecutive_bow_violations=bow_v,
            diagnostics=tuple(sorted(set(diags))),
        )
