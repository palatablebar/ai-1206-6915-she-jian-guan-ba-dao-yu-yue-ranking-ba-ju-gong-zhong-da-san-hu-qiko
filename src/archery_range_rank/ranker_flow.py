"""End-to-end orchestration pipeline connecting all eight archery range ranking modules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from archery_range_rank.archer_pref_prep import ArcherPrefPrepService, RawArcherRequest
from archery_range_rank.archery_rank_journal import ArcheryRankJournalService, JournalExportSummary
from archery_range_rank.bow_welford_norm import BowWelfordNormService, LaneTelemetry
from archery_range_rank.distance_div_mix import DistanceDivMixService, DiversificationConfig
from archery_range_rank.lane_match_ranker import (
    BatchLaneSlot,
    LaneMatchRankerService,
)
from archery_range_rank.range_policy_vault import (
    InvalidationBroadcastReceipt,
    PolicyEdition,
    RangePolicyVaultService,
)
from archery_range_rank.range_ranking_eval import EvalQueryInput, EvalSuiteReport, RangeRankingEvalService
from archery_range_rank.target_maint_rerank import (
    MaintenanceWindow,
    TargetMaintRerankService,
    parse_utc_iso,
)
from archery_range_rank.wal_store import WalDatabase


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class ArcheryRankingPipeline:
    """Coordinates preference prep, Welford norm, scoring, diversification, maintenance, vault, journal, and eval."""

    def __init__(
        self,
        db_path: str | Path = "/tmp/archery_range_rank.sqlite3",
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        root = _default_repo_root()
        self.policy_path = Path(policy_path) if policy_path else root / "configs" / "range_policy.json"
        self.seed_path = Path(seed_path) if seed_path else root / "configs" / "lane_seed.json"

        default_policy = json.loads(self.policy_path.read_text(encoding="utf-8"))
        seed_data = json.loads(self.seed_path.read_text(encoding="utf-8"))

        self.db = WalDatabase(db_path)
        self.pref_service = ArcherPrefPrepService(
            default_reference_utc=parse_utc_iso(seed_data.get("reference_time_utc", "2026-12-06T11:00:00Z"))
        )
        self.norm_service = BowWelfordNormService()
        self.ranker_service = LaneMatchRankerService()
        self.rerank_service = TargetMaintRerankService()
        self.journal_service = ArcheryRankJournalService(self.db)
        self.policy_vault = RangePolicyVaultService(
            self.db,
            ranker=self.ranker_service,
            reranker=self.rerank_service,
            journal=self.journal_service,
        )
        self.eval_service = RangeRankingEvalService()

        self.policy_vault.bootstrap_default(default_policy)
        self.lanes: list[LaneTelemetry] = []
        self.maint_windows: list[MaintenanceWindow] = []
        self.butt_replaced_by_lane: dict[str, str] = {}
        self.load_lane_catalog(seed_data)

    def load_lane_catalog(self, seed_data: dict[str, Any]) -> None:
        """Load lane telemetry and maintenance windows and fit frozen Welford profile."""
        raw_lanes = seed_data.get("lanes", [])
        self.lanes = [LaneTelemetry.from_dict(item) for item in raw_lanes]
        self.butt_replaced_by_lane = {
            item["lane_id"]: str(item.get("butt_replaced_at_utc", ""))
            for item in raw_lanes
        }
        windows: list[MaintenanceWindow] = []
        for item in raw_lanes:
            lid = str(item["lane_id"])
            for win in item.get("maintenance_windows", []):
                windows.append(
                    MaintenanceWindow(
                        lane_id=lid,
                        window_id=str(win["window_id"]),
                        start_utc=parse_utc_iso(win["start"]),
                        end_utc=parse_utc_iso(win["end"]),
                        reason=str(win.get("reason", "")),
                    )
                )
        self.maint_windows = windows
        self.feature_profile, self.normalized_lanes = self.norm_service.fit_transform(self.lanes)

    def _active_div_service(self, policy_payload: dict[str, Any]) -> DistanceDivMixService:
        cfg = DiversificationConfig(
            sliding_window_size=int(policy_payload.get("sliding_window_size", 3)),
            max_consecutive_same_distance=int(policy_payload.get("max_consecutive_same_distance", 1)),
            max_consecutive_same_bow=int(policy_payload.get("max_consecutive_same_bow", 1)),
        )
        return DistanceDivMixService(cfg)

    def rank_request(
        self,
        raw_request: RawArcherRequest | dict[str, Any],
        *,
        extra_windows: Sequence[MaintenanceWindow] = (),
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Run full ranking pipeline for a single archer reservation request."""
        edition = self.policy_vault.get_active_edition()
        policy = edition.payload
        sanitized = self.pref_service.prepare(raw_request)

        score_res = self.ranker_service.score_single(
            sanitized,
            self.normalized_lanes,
            use_cache=use_cache,
        )

        div_service = self._active_div_service(policy)
        all_windows = list(self.maint_windows) + list(extra_windows)

        if score_res.is_ood:
            div_res = div_service.diversify((), 0, policy.get("distance_quotas", {}))
            rerank_res = self.rerank_service.rerank(
                sanitized.request_id,
                (),
                sanitized.slot_start_utc,
                sanitized.slot_end_utc,
                all_windows,
                self.butt_replaced_by_lane,
                use_cache=use_cache,
            )
            journal_rec = self.journal_service.record_decision(
                rerank_res,
                is_ood_rejected=True,
                rejection_reason=score_res.rejection_reason,
                quota_summary=div_res.quota_report.to_dict(),
                extra_diagnostics=score_res.diagnostics,
            )
        else:
            # Score more candidates before maintenance filtering so top_k survives maintenance drops
            pre_pool_k = min(len(score_res.scores), max(sanitized.top_k, sanitized.top_k + 3))
            div_res = div_service.diversify(
                score_res.scores,
                pre_pool_k,
                policy.get("distance_quotas", {}),
            )
            rerank_res = self.rerank_service.rerank(
                sanitized.request_id,
                div_res.selected_lanes,
                sanitized.slot_start_utc,
                sanitized.slot_end_utc,
                all_windows,
                self.butt_replaced_by_lane,
                use_cache=use_cache,
            )
            trimmed_lanes = rerank_res.available_lanes[: sanitized.top_k]
            if len(trimmed_lanes) != len(rerank_res.available_lanes):
                from archery_range_rank.target_maint_rerank.contracts import MaintRerankResult

                rerank_res = MaintRerankResult(
                    request_id=rerank_res.request_id,
                    config_hash=rerank_res.config_hash,
                    slot_start_utc=rerank_res.slot_start_utc,
                    slot_end_utc=rerank_res.slot_end_utc,
                    is_peak_slot=rerank_res.is_peak_slot,
                    available_lanes=trimmed_lanes,
                    blocked_lanes=rerank_res.blocked_lanes,
                    window_overlaps_detected=rerank_res.window_overlaps_detected,
                    cache_hit=rerank_res.cache_hit,
                    diagnostics=rerank_res.diagnostics,
                )
            journal_rec = self.journal_service.record_decision(
                rerank_res,
                is_ood_rejected=False,
                rejection_reason="",
                quota_summary=div_res.quota_report.to_dict(),
                extra_diagnostics=div_res.diagnostics,
            )

        return {
            "policy_version": edition.version,
            "config_hash": edition.config_hash,
            "sanitized_request": sanitized.to_dict(),
            "ranking": score_res.to_dict(),
            "diversification": div_res.to_dict(),
            "maintenance_rerank": rerank_res.to_dict(),
            "journal_entry": {
                "entry_id": journal_rec.entry_id,
                "seq_id": journal_rec.seq_id,
                "entry_hash": journal_rec.entry_hash,
                "prev_entry_hash": journal_rec.prev_entry_hash,
            },
        }

    def rank_batch_invariant(
        self,
        raw_requests: Sequence[dict[str, Any]],
        pad_to_slots: int = 0,
    ) -> list[dict[str, Any]]:
        """Score a batch of requests with optional dynamic padding while maintaining batch invariance."""
        batch_items: list[tuple[Any, list[BatchLaneSlot]]] = []
        base_slots = [BatchLaneSlot(lane_features=nf, is_padding=False) for nf in self.normalized_lanes]
        for idx, req_dict in enumerate(raw_requests):
            sanitized = self.pref_service.prepare(req_dict)
            # Simulate variable-length candidate subsets plus dynamic padding
            keep_count = max(3, len(base_slots) - (idx % 3))
            slots = list(base_slots[:keep_count])
            while len(slots) < pad_to_slots:
                slots.append(BatchLaneSlot(lane_features=None, is_padding=True))
            batch_items.append((sanitized, slots))

        results = self.ranker_service.score_batch(batch_items, use_cache=False)
        return [res.to_dict() for res in results]

    def publish_policy(
        self,
        new_payload: dict[str, Any],
        expected_version: int,
        author: str = "operator",
        note: str = "Policy update",
    ) -> tuple[PolicyEdition, InvalidationBroadcastReceipt]:
        """Publish new policy edition and invalidate downstream caches."""
        return self.policy_vault.publish_policy(new_payload, expected_version, author=author, note=note)

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        author: str = "operator",
        note: str = "Policy rollback",
    ) -> tuple[PolicyEdition, InvalidationBroadcastReceipt]:
        """Roll back policy edition and invalidate downstream caches."""
        return self.policy_vault.rollback_policy(target_version, expected_version, author=author, note=note)

    def export_journal(self, target_path: str | Path) -> JournalExportSummary:
        """Atomically export journal entries to JSON file."""
        return self.journal_service.export_atomic_json(target_path)

    def run_eval(self, eval_payload: dict[str, Any]) -> EvalSuiteReport:
        """Execute offline evaluation probe over ranking dataset."""
        cutoff_k = int(eval_payload.get("cutoff_k", 5))
        target_dist = eval_payload.get("target_distance_distribution")
        queries = [EvalQueryInput.from_dict(q) for q in eval_payload.get("queries", [])]
        return self.eval_service.evaluate_suite(
            queries,
            cutoff_k=cutoff_k,
            target_distance_dist=target_dist,
        )

    def run_demo(self, export_path: str | Path | None = None) -> dict[str, Any]:
        """Run clean demo requests + offline eval + atomic journal export."""
        root = _default_repo_root()
        requests_data = json.loads((root / "sample_data" / "archer_requests_mixed.json").read_text(encoding="utf-8"))
        eval_data = json.loads((root / "sample_data" / "eval_relevance_edge.json").read_text(encoding="utf-8"))

        ranked = [self.rank_request(req) for req in requests_data.get("clean_requests", [])]
        eval_report = self.run_eval(eval_data)
        chain = self.journal_service.verify_chain()
        summary: dict[str, Any] = {
            "mode": "demo",
            "policy": self.policy_vault.get_active_edition().to_dict(),
            "ranked_requests": ranked,
            "eval_summary": eval_report.to_dict(),
            "journal_chain": chain.to_dict(),
        }
        if export_path:
            summary["export"] = self.export_journal(export_path).to_dict()
        return summary

    def run_degraded(self) -> dict[str, Any]:
        """Run dirty requests, OOD rejection, zero-variance Welford, and overlapping maintenance checks."""
        root = _default_repo_root()
        requests_data = json.loads((root / "sample_data" / "archer_requests_mixed.json").read_text(encoding="utf-8"))
        dirty_maint = json.loads((root / "sample_data" / "maint_windows_dirty.json").read_text(encoding="utf-8"))

        extra_windows = [
            MaintenanceWindow(
                lane_id=str(w["lane_id"]),
                window_id=str(w["window_id"]),
                start_utc=parse_utc_iso(w["start"]),
                end_utc=parse_utc_iso(w["end"]),
                reason=str(w.get("reason", "")),
            )
            for w in dirty_maint.get("windows", [])
        ]
        dirty_results = [
            self.rank_request(req, extra_windows=extra_windows)
            for req in requests_data.get("dirty_requests", [])
        ]

        const_lanes = [
            LaneTelemetry.from_dict(item)
            for item in dirty_maint.get("constant_telemetry_lanes", [])
        ]
        const_profile, const_norm = self.norm_service.fit_transform(const_lanes)

        return {
            "mode": "degraded",
            "dirty_request_results": dirty_results,
            "constant_telemetry_profile": const_profile.to_dict(),
            "constant_telemetry_normalized": [n.to_dict() for n in const_norm],
            "journal_chain": self.journal_service.verify_chain().to_dict(),
        }
