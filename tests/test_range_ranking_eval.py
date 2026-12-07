"""Unit tests for range_ranking_eval module."""

import math
import unittest

from archery_range_rank.range_ranking_eval import (
    EvalQueryInput,
    RangeRankingEvalService,
    RankedItemSample,
)


class TestRangeRankingEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = RangeRankingEvalService()

    def test_perfect_ranking_yields_unit_ndcg_and_mrr(self) -> None:
        query = EvalQueryInput(
            query_id="Q-PERF",
            ranked_lanes=(
                RankedItemSample("L1", 18, "recurve"),
                RankedItemSample("L2", 30, "compound"),
                RankedItemSample("L3", 10, "barebow"),
            ),
            relevance={"L1": 3, "L2": 2, "L3": 1},
        )
        m = self.svc.evaluate_query(query, cutoff_k=3)
        self.assertEqual(m.status_code, "OK")
        self.assertAlmostEqual(m.ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(m.mrr_at_k, 1.0, places=6)
        self.assertEqual(m.adjacent_repeat_rate, 0.0)

    def test_empty_candidate_pool_safe(self) -> None:
        query = EvalQueryInput(query_id="Q-EMPTY", ranked_lanes=(), relevance={"L1": 3})
        m = self.svc.evaluate_query(query, cutoff_k=5)
        self.assertEqual(m.status_code, "EMPTY_CANDIDATE_POOL")
        self.assertEqual(m.ndcg_at_k, 0.0)
        self.assertTrue(math.isfinite(m.distance_entropy))

    def test_no_relevant_lanes_and_all_negative_pool_safe(self) -> None:
        q_no_rel = EvalQueryInput(
            query_id="Q-NOREL",
            ranked_lanes=(RankedItemSample("L1", 18, "recurve"),),
            relevance={},
        )
        m_no_rel = self.svc.evaluate_query(q_no_rel, cutoff_k=5)
        self.assertEqual(m_no_rel.status_code, "NO_RELEVANT_LANES")
        self.assertEqual(m_no_rel.ndcg_at_k, 0.0)

        q_all_neg = EvalQueryInput(
            query_id="Q-NEG",
            ranked_lanes=(
                RankedItemSample("L1", 18, "recurve"),
                RankedItemSample("L2", 30, "compound"),
            ),
            relevance={"L1": 0, "L2": 0},
        )
        m_all_neg = self.svc.evaluate_query(q_all_neg, cutoff_k=5)
        self.assertEqual(m_all_neg.status_code, "ALL_NEGATIVE_POOL")
        self.assertEqual(m_all_neg.ndcg_at_k, 0.0)

    def test_invalid_cutoff_k_handled_without_exception(self) -> None:
        q = EvalQueryInput("Q-K0", (RankedItemSample("L1", 18, "recurve"),), {"L1": 2})
        m = self.svc.evaluate_query(q, cutoff_k=0)
        self.assertEqual(m.status_code, "INVALID_CUTOFF_K")
        self.assertEqual(m.ndcg_at_k, 0.0)

    def test_entropy_and_quota_l1_deviation_computation(self) -> None:
        q = EvalQueryInput(
            query_id="Q-DIV",
            ranked_lanes=(
                RankedItemSample("L1", 10, "barebow"),
                RankedItemSample("L2", 18, "recurve"),
                RankedItemSample("L3", 30, "compound"),
                RankedItemSample("L4", 50, "compound"),
            ),
            relevance={"L1": 1, "L2": 2, "L3": 1, "L4": 1},
        )
        m = self.svc.evaluate_query(
            q,
            cutoff_k=4,
            target_distance_dist={10: 0.25, 18: 0.25, 30: 0.25, 50: 0.25},
        )
        self.assertAlmostEqual(m.distance_entropy, 2.0, places=6)
        self.assertAlmostEqual(m.quota_l1_deviation, 0.0, places=6)

    def test_suite_aggregation_counts_boundary_queries_separately(self) -> None:
        queries = [
            EvalQueryInput("Q1", (RankedItemSample("L1", 18, "recurve"),), {"L1": 2}),
            EvalQueryInput("Q2", (), {"L1": 3}),
            EvalQueryInput("Q3", (RankedItemSample("L2", 30, "compound"),), {"L2": 0}),
        ]
        report = self.svc.evaluate_suite(queries, cutoff_k=5)
        self.assertEqual(report.total_queries, 3)
        self.assertEqual(report.valid_queries, 1)
        self.assertEqual(report.empty_pool_count, 1)
        self.assertEqual(report.all_negative_count, 1)
        self.assertAlmostEqual(report.mean_ndcg_at_k, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
