"""Offline NDCG@K, MRR@K, entropy, and quota deviation evaluator with empty-pool protection."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from .contracts import (
    EvalQueryInput,
    EvalSuiteReport,
    QueryEvalMetrics,
)


def _shannon_entropy(counts: Mapping[object, int]) -> float:
    """Compute base-2 Shannon entropy over non-empty category counts."""
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            entropy -= p * math.log2(p)
    return entropy


def _dcg_at_k(gains: Sequence[float], k: int) -> float:
    """Compute discounted cumulative gain up to cutoff k."""
    dcg = 0.0
    for idx, rel in enumerate(gains[:k]):
        if rel > 0.0:
            dcg += (2.0 ** rel - 1.0) / math.log2(idx + 2)
    return dcg


class RangeRankingEvalService:
    """Evaluates ranked lane lists on relevance and distance/bow diversity safely."""

    def evaluate_query(
        self,
        query: EvalQueryInput,
        cutoff_k: int = 5,
        target_distance_dist: Mapping[int | str, float] | None = None,
    ) -> QueryEvalMetrics:
        """Compute NDCG@K, MRR@K, entropies, and L1 quota deviation for one query."""
        if cutoff_k <= 0:
            return QueryEvalMetrics(
                query_id=query.query_id,
                status_code="INVALID_CUTOFF_K",
                ndcg_at_k=0.0,
                mrr_at_k=0.0,
                distance_entropy=0.0,
                bow_entropy=0.0,
                quota_l1_deviation=0.0,
                adjacent_repeat_rate=0.0,
            )

        if not query.ranked_lanes:
            return QueryEvalMetrics(
                query_id=query.query_id,
                status_code="EMPTY_CANDIDATE_POOL",
                ndcg_at_k=0.0,
                mrr_at_k=0.0,
                distance_entropy=0.0,
                bow_entropy=0.0,
                quota_l1_deviation=0.0,
                adjacent_repeat_rate=0.0,
            )

        top_items = query.ranked_lanes[:cutoff_k]
        dist_counts: dict[int, int] = {}
        bow_counts: dict[str, int] = {}
        for item in top_items:
            dist_counts[item.distance_m] = dist_counts.get(item.distance_m, 0) + 1
            bow_counts[item.bow_type] = bow_counts.get(item.bow_type, 0) + 1

        dist_entropy = _shannon_entropy(dist_counts)
        bow_entropy = _shannon_entropy(bow_counts)

        if len(top_items) <= 1:
            adj_repeat = 0.0
        else:
            repeats = sum(
                1
                for i in range(1, len(top_items))
                if top_items[i].distance_m == top_items[i - 1].distance_m
                or top_items[i].bow_type == top_items[i - 1].bow_type
            )
            adj_repeat = repeats / (len(top_items) - 1)

        quota_l1 = 0.0
        if target_distance_dist:
            norm_target = {int(k): max(0.0, float(v)) for k, v in target_distance_dist.items()}
            t_sum = sum(norm_target.values())
            if t_sum > 0.0:
                norm_target = {k: v / t_sum for k, v in norm_target.items()}
                all_dists = set(norm_target) | set(dist_counts)
                n_top = len(top_items)
                quota_l1 = sum(
                    abs((dist_counts.get(d, 0) / n_top) - norm_target.get(d, 0.0))
                    for d in all_dists
                )

        positive_rels = [v for v in query.relevance.values() if v > 0.0]
        if not query.relevance:
            return QueryEvalMetrics(
                query_id=query.query_id,
                status_code="NO_RELEVANT_LANES",
                ndcg_at_k=0.0,
                mrr_at_k=0.0,
                distance_entropy=dist_entropy,
                bow_entropy=bow_entropy,
                quota_l1_deviation=quota_l1,
                adjacent_repeat_rate=adj_repeat,
            )
        if not positive_rels:
            return QueryEvalMetrics(
                query_id=query.query_id,
                status_code="ALL_NEGATIVE_POOL",
                ndcg_at_k=0.0,
                mrr_at_k=0.0,
                distance_entropy=dist_entropy,
                bow_entropy=bow_entropy,
                quota_l1_deviation=quota_l1,
                adjacent_repeat_rate=adj_repeat,
            )

        actual_gains = [max(0.0, float(query.relevance.get(item.lane_id, 0.0))) for item in top_items]
        ideal_gains = sorted((max(0.0, float(v)) for v in query.relevance.values()), reverse=True)
        dcg = _dcg_at_k(actual_gains, cutoff_k)
        idcg = _dcg_at_k(ideal_gains, cutoff_k)
        ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

        mrr = 0.0
        for idx, g in enumerate(actual_gains):
            if g > 0.0:
                mrr = 1.0 / (idx + 1)
                break

        return QueryEvalMetrics(
            query_id=query.query_id,
            status_code="OK",
            ndcg_at_k=ndcg,
            mrr_at_k=mrr,
            distance_entropy=dist_entropy,
            bow_entropy=bow_entropy,
            quota_l1_deviation=quota_l1,
            adjacent_repeat_rate=adj_repeat,
        )

    def evaluate_suite(
        self,
        queries: Sequence[EvalQueryInput],
        cutoff_k: int = 5,
        target_distance_dist: Mapping[int | str, float] | None = None,
    ) -> EvalSuiteReport:
        """Aggregate evaluation metrics across a list of queries safely."""
        results = [
            self.evaluate_query(q, cutoff_k=cutoff_k, target_distance_dist=target_distance_dist)
            for q in queries
        ]
        empty_pool_count = sum(1 for r in results if r.status_code == "EMPTY_CANDIDATE_POOL")
        no_rel_count = sum(1 for r in results if r.status_code == "NO_RELEVANT_LANES")
        all_neg_count = sum(1 for r in results if r.status_code == "ALL_NEGATIVE_POOL")
        valid_rows = [r for r in results if r.status_code == "OK"]
        non_empty_rows = [r for r in results if r.status_code != "EMPTY_CANDIDATE_POOL"]

        def _mean(rows: Sequence[QueryEvalMetrics], attr: str) -> float:
            if not rows:
                return 0.0
            return sum(getattr(r, attr) for r in rows) / len(rows)

        return EvalSuiteReport(
            cutoff_k=cutoff_k,
            total_queries=len(results),
            valid_queries=len(valid_rows),
            empty_pool_count=empty_pool_count,
            no_relevant_count=no_rel_count,
            all_negative_count=all_neg_count,
            mean_ndcg_at_k=_mean(valid_rows, "ndcg_at_k"),
            mean_mrr_at_k=_mean(valid_rows, "mrr_at_k"),
            mean_distance_entropy=_mean(non_empty_rows, "distance_entropy"),
            mean_bow_entropy=_mean(non_empty_rows, "bow_entropy"),
            mean_quota_l1_deviation=_mean(non_empty_rows, "quota_l1_deviation"),
            mean_adjacent_repeat_rate=_mean(non_empty_rows, "adjacent_repeat_rate"),
            per_query=tuple(results),
        )
