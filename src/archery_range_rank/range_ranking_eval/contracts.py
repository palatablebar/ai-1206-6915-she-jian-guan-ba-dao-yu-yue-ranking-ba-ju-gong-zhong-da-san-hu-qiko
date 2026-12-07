"""Data contracts for offline ranking quality and diversity distribution evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RankedItemSample:
    """Single ranked lane item evaluated against ground-truth relevance and quotas."""

    lane_id: str
    distance_m: int
    bow_type: str


@dataclass(frozen=True)
class EvalQueryInput:
    """Offline evaluation query case with ranked lanes and graded relevance labels."""

    query_id: str
    ranked_lanes: tuple[RankedItemSample, ...]
    relevance: dict[str, float]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvalQueryInput":
        """Build EvalQueryInput from dictionary."""
        items = tuple(
            RankedItemSample(
                lane_id=str(item["lane_id"]),
                distance_m=int(item.get("distance_m", 18)),
                bow_type=str(item.get("bow_type", "recurve")),
            )
            for item in payload.get("ranked_lanes", [])
        )
        rel = {str(k): float(v) for k, v in (payload.get("relevance") or {}).items()}
        return cls(
            query_id=str(payload.get("query_id", "Q-UNKNOWN")),
            ranked_lanes=items,
            relevance=rel,
        )


@dataclass(frozen=True)
class QueryEvalMetrics:
    """Per-query ranking accuracy and diversity metrics with explicit boundary status code."""

    query_id: str
    status_code: str
    ndcg_at_k: float
    mrr_at_k: float
    distance_entropy: float
    bow_entropy: float
    quota_l1_deviation: float
    adjacent_repeat_rate: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-query metrics."""
        return {
            "query_id": self.query_id,
            "status_code": self.status_code,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "mrr_at_k": round(self.mrr_at_k, 6),
            "distance_entropy": round(self.distance_entropy, 6),
            "bow_entropy": round(self.bow_entropy, 6),
            "quota_l1_deviation": round(self.quota_l1_deviation, 6),
            "adjacent_repeat_rate": round(self.adjacent_repeat_rate, 6),
        }


@dataclass(frozen=True)
class EvalSuiteReport:
    """Aggregated offline evaluation metrics across all queries."""

    cutoff_k: int
    total_queries: int
    valid_queries: int
    empty_pool_count: int
    no_relevant_count: int
    all_negative_count: int
    mean_ndcg_at_k: float
    mean_mrr_at_k: float
    mean_distance_entropy: float
    mean_bow_entropy: float
    mean_quota_l1_deviation: float
    mean_adjacent_repeat_rate: float
    per_query: tuple[QueryEvalMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize suite evaluation report."""
        return {
            "cutoff_k": self.cutoff_k,
            "total_queries": self.total_queries,
            "valid_queries": self.valid_queries,
            "empty_pool_count": self.empty_pool_count,
            "no_relevant_count": self.no_relevant_count,
            "all_negative_count": self.all_negative_count,
            "mean_ndcg_at_k": round(self.mean_ndcg_at_k, 6),
            "mean_mrr_at_k": round(self.mean_mrr_at_k, 6),
            "mean_distance_entropy": round(self.mean_distance_entropy, 6),
            "mean_bow_entropy": round(self.mean_bow_entropy, 6),
            "mean_quota_l1_deviation": round(self.mean_quota_l1_deviation, 6),
            "mean_adjacent_repeat_rate": round(self.mean_adjacent_repeat_rate, 6),
            "per_query": [q.to_dict() for q in self.per_query],
        }
