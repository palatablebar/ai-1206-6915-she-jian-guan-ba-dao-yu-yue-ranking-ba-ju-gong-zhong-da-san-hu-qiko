"""Unit tests for distance_div_mix module."""

from decimal import Decimal
import unittest

from archery_range_rank.distance_div_mix import (
    DistanceDivMixService,
    DiversificationConfig,
    allocate_distance_quotas,
)
from archery_range_rank.lane_match_ranker import LaneScoreRecord


def _make_record(lane_id: str, dist: int, bow: str, prob: float) -> LaneScoreRecord:
    return LaneScoreRecord(
        lane_id=lane_id,
        distance_m=dist,
        bow_type=bow,
        raw_logit=prob * 5.0,
        calibrated_prob=prob,
        bow_compatible=True,
        distance_gap_m=0,
        composite_quality=0.5,
    )


class TestDistanceDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.div = DistanceDivMixService(
            DiversificationConfig(
                sliding_window_size=3,
                max_consecutive_same_distance=1,
                max_consecutive_same_bow=1,
            )
        )

    def test_decimal_largest_remainder_quota_conservation(self) -> None:
        # Repeating thirds: 10 slots across 3 distances -> 4, 3, 3 (sum=10)
        report_thirds = allocate_distance_quotas(
            10,
            {10: Decimal("1") / Decimal("3"), 18: Decimal("1") / Decimal("3"), 30: Decimal("1") / Decimal("3")},
        )
        self.assertTrue(report_thirds.conserved)
        self.assertEqual(sum(report_thirds.allocated_by_distance.values()), 10)
        self.assertEqual(report_thirds.allocated_by_distance, {10: 4, 18: 3, 30: 3})

        # Standard 4-distance archery policy across 7 slots
        report_std = allocate_distance_quotas(7, {10: "0.20", 18: "0.35", 30: "0.25", 50: "0.20"})
        self.assertTrue(report_std.conserved)
        self.assertEqual(sum(report_std.allocated_by_distance.values()), 7)
        self.assertEqual(report_std.allocated_by_distance[18], 3)

    def test_sliding_window_prevents_adjacent_distance_and_bow_repeats(self) -> None:
        candidates = [
            _make_record("L-18-1", 18, "recurve", 0.30),
            _make_record("L-18-2", 18, "recurve", 0.28),
            _make_record("L-30-1", 30, "compound", 0.22),
            _make_record("L-10-1", 10, "barebow", 0.12),
            _make_record("L-50-1", 50, "compound", 0.08),
        ]
        res = self.div.diversify(candidates, top_k=5, distance_weights={10: "0.2", 18: "0.4", 30: "0.2", 50: "0.2"})
        self.assertEqual(len(res.selected_lanes), 5)
        self.assertEqual(res.consecutive_distance_violations, 0)
        self.assertEqual(res.consecutive_bow_violations, 0)

    def test_homogeneous_pool_relaxes_gracefully_with_diagnostic(self) -> None:
        candidates = [
            _make_record("L-18-A", 18, "recurve", 0.50),
            _make_record("L-18-B", 18, "recurve", 0.30),
            _make_record("L-18-C", 18, "recurve", 0.20),
        ]
        res = self.div.diversify(candidates, top_k=3, distance_weights={18: "1.0"})
        self.assertEqual(len(res.selected_lanes), 3)
        self.assertGreater(res.consecutive_distance_violations, 0)
        self.assertTrue(any(d.startswith("DIVERSITY_RELAXED:") for d in res.diagnostics))

    def test_quota_shortfall_diagnosed_when_distance_supply_scarce(self) -> None:
        candidates = [
            _make_record("L-10-A", 10, "barebow", 0.50),
            _make_record("L-18-A", 18, "recurve", 0.30),
            _make_record("L-30-A", 30, "compound", 0.20),
        ]
        res = self.div.diversify(candidates, top_k=3, distance_weights={50: "1.0"})
        self.assertEqual(len(res.selected_lanes), 3)
        self.assertIn("QUOTA_SHORTFALL:50m:3", res.diagnostics)

    def test_zero_total_slots_and_empty_candidates(self) -> None:
        report = allocate_distance_quotas(0, {10: "0.5", 18: "0.5"})
        self.assertTrue(report.conserved)
        self.assertEqual(report.allocated_by_distance, {10: 0, 18: 0})
        res = self.div.diversify([], top_k=5, distance_weights={10: "0.5", 18: "0.5"})
        self.assertEqual(res.selected_lanes, ())

    def test_negative_weight_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            allocate_distance_quotas(5, {10: "-0.1", 18: "1.1"})

    def test_feasibility_search_finds_lineup_when_greedy_would_dead_end(self) -> None:
        # Greedy picks L-18-A (highest prob) then dead-ends: the only 30m lane shares
        # its bow, violating max_consecutive_same_bow. A feasible lineup exists by
        # starting with the lower-prob compound 18m lane instead.
        candidates = [
            _make_record("L-18-A", 18, "recurve", 0.90),
            _make_record("L-18-B", 18, "compound", 0.85),
            _make_record("L-30-A", 30, "recurve", 0.80),
        ]
        res = self.div.diversify(candidates, top_k=2, distance_weights={18: "0.5", 30: "0.5"})
        self.assertEqual([s.lane_id for s in res.selected_lanes], ["L-18-B", "L-30-A"])
        self.assertEqual(res.achieved_by_distance, {18: 1, 30: 1})
        self.assertEqual(res.consecutive_distance_violations, 0)
        self.assertEqual(res.consecutive_bow_violations, 0)
        self.assertFalse(any(d.startswith("DIVERSITY_RELAXED:") for d in res.diagnostics))
        self.assertTrue(all(s.quota_bucket_satisfied for s in res.selected_lanes))

    def test_feasibility_search_interleaves_scarce_bows(self) -> None:
        # Two recurves must be separated by the lone barebow/compound lanes; whenever
        # such an interleaving exists the final lineup must uphold the bow cap.
        candidates = [
            _make_record("L-18-A", 18, "recurve", 0.90),
            _make_record("L-30-A", 30, "recurve", 0.85),
            _make_record("L-10-A", 10, "barebow", 0.80),
            _make_record("L-50-A", 50, "compound", 0.75),
        ]
        res = self.div.diversify(
            candidates,
            top_k=4,
            distance_weights={10: "0.25", 18: "0.25", 30: "0.25", 50: "0.25"},
        )
        self.assertEqual(len(res.selected_lanes), 4)
        self.assertEqual(res.achieved_by_distance, {10: 1, 18: 1, 30: 1, 50: 1})
        self.assertEqual(res.consecutive_bow_violations, 0)
        self.assertEqual(res.consecutive_distance_violations, 0)

    def test_infeasible_pool_still_degrades_with_relaxed_diagnostics(self) -> None:
        # No feasible arrangement exists (single distance, single bow, cap 1):
        # the deterministic relaxed fallback must still fill the lineup.
        candidates = [
            _make_record("L-18-A", 18, "recurve", 0.50),
            _make_record("L-18-B", 18, "recurve", 0.40),
            _make_record("L-18-C", 18, "recurve", 0.30),
        ]
        res = self.div.diversify(candidates, top_k=3, distance_weights={18: "1.0"})
        self.assertEqual(len(res.selected_lanes), 3)
        self.assertGreater(res.consecutive_distance_violations, 0)
        self.assertTrue(any(d.startswith("DIVERSITY_RELAXED:") for d in res.diagnostics))

    def test_feasibility_budget_exhaustion_falls_back_deterministically(self) -> None:
        candidates = [
            _make_record("L-18-A", 18, "recurve", 0.90),
            _make_record("L-18-B", 18, "compound", 0.85),
            _make_record("L-30-A", 30, "recurve", 0.80),
        ]
        self.div.feasibility_node_budget = 1
        try:
            res = self.div.diversify(candidates, top_k=2, distance_weights={18: "0.5", 30: "0.5"})
        finally:
            self.div.feasibility_node_budget = 200_000
        # Budget blew up before a feasible lineup was proven: relaxed fallback fills slots
        self.assertEqual(len(res.selected_lanes), 2)


if __name__ == "__main__":
    unittest.main()
