"""End-to-end orchestration pipeline connecting all eight archery range ranking modules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from archery_range_rank.archer_pref_prep import ArcherPrefPrepService, RawArcherRequest
from archery_range_rank.archery_rank_journal import ArcheryRankJournalService, JournalExportSummary
from archery_range_rank.bow_welford_norm import BowWelfordNormService, LaneTelemetry
from archery_range_rank.distance_div_mix import (
    DistanceDivMixService,
    DiversificationConfig,
    DiversifiedLaneSlot,
    DiversifiedRankingResult,
    allocate_distance_quotas,
)
from archery_range_rank.lane_match_ranker import (
    BatchLaneSlot,
    LaneMatchRankerService,
    LaneScoreRecord,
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
        """Run full ranking pipeline for a single archer reservation request.

        Pipeline order: sanitize -> score -> first-batch diversify -> maintenance
        filter over the full scored pool (bookable lane list) -> feasibility-guaranteed
        final lineup with backfill -> booking receipt reconciliation -> journal.
        """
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
        quotas = policy.get("distance_quotas", {})

        if score_res.is_ood:
            first_batch_res = div_service.diversify((), 0, quotas)
            rerank_res = self.rerank_service.rerank(
                sanitized.request_id,
                (),
                sanitized.slot_start_utc,
                sanitized.slot_end_utc,
                all_windows,
                self.butt_replaced_by_lane,
                use_cache=use_cache,
            )
            final_res = div_service.diversify((), 0, quotas)
            receipt = self._build_booking_receipt(
                edition, sanitized, first_batch_res, final_res, rerank_res, quotas
            )
            journal_rec = self.journal_service.record_decision(
                rerank_res,
                is_ood_rejected=True,
                rejection_reason=score_res.rejection_reason,
                quota_summary=final_res.quota_report.to_dict(),
                extra_diagnostics=score_res.diagnostics,
                final_lane_ids=(),
                receipt=receipt,
            )
        else:
            # First batch: feasibility-guaranteed pre-maintenance top_k lineup
            first_batch_res = div_service.diversify(
                score_res.scores,
                sanitized.top_k,
                quotas,
            )
            # Bookable lane list: run maintenance filtering over the FULL scored pool
            pool_slots = [
                DiversifiedLaneSlot(
                    rank_pos=idx + 1,
                    lane_id=rec.lane_id,
                    distance_m=rec.distance_m,
                    bow_type=rec.bow_type,
                    calibrated_prob=rec.calibrated_prob,
                    raw_logit=rec.raw_logit,
                    quota_bucket_satisfied=False,
                )
                for idx, rec in enumerate(score_res.scores)
            ]
            rerank_res = self.rerank_service.rerank(
                sanitized.request_id,
                pool_slots,
                sanitized.slot_start_utc,
                sanitized.slot_end_utc,
                all_windows,
                self.butt_replaced_by_lane,
                use_cache=use_cache,
            )
            # Final lineup: re-decide positions by freshness/peak-adjusted score over
            # bookable lanes, backfilling from the bookable surplus whenever the first
            # batch falls short, while upholding quotas and sliding-window caps.
            final_records = [
                LaneScoreRecord(
                    lane_id=item.lane_id,
                    distance_m=item.distance_m,
                    bow_type=item.bow_type,
                    raw_logit=item.final_score,
                    calibrated_prob=item.final_score,
                    bow_compatible=True,
                    distance_gap_m=0,
                    composite_quality=0.0,
                )
                for item in rerank_res.available_lanes
            ]
            final_res = div_service.diversify(final_records, sanitized.top_k, quotas)
            receipt = self._build_booking_receipt(
                edition, sanitized, first_batch_res, final_res, rerank_res, quotas
            )
            journal_rec = self.journal_service.record_decision(
                rerank_res,
                is_ood_rejected=False,
                rejection_reason="",
                quota_summary=final_res.quota_report.to_dict(),
                extra_diagnostics=tuple(sorted(set(first_batch_res.diagnostics + final_res.diagnostics))),
                final_lane_ids=[slot.lane_id for slot in final_res.selected_lanes],
                receipt=receipt,
            )

        return {
            "policy_version": edition.version,
            "config_hash": edition.config_hash,
            "sanitized_request": sanitized.to_dict(),
            "ranking": score_res.to_dict(),
            "diversification": first_batch_res.to_dict(),
            "maintenance_rerank": rerank_res.to_dict(),
            "bookable_lanes": [item.to_dict() for item in rerank_res.available_lanes],
            "final_lineup": self._enrich_final_lineup(final_res, rerank_res, first_batch_res),
            "receipt": receipt,
            "journal_entry": {
                "entry_id": journal_rec.entry_id,
                "seq_id": journal_rec.seq_id,
                "entry_hash": journal_rec.entry_hash,
                "prev_entry_hash": journal_rec.prev_entry_hash,
            },
        }

    def _enrich_final_lineup(
        self,
        final_res: DiversifiedRankingResult,
        rerank_res: Any,
        first_batch_res: DiversifiedRankingResult,
    ) -> dict[str, Any]:
        """Join finalized slots with rerank scoring details and substitute flags."""
        first_ids = {slot.lane_id for slot in first_batch_res.selected_lanes}
        rerank_by_id = {item.lane_id: item for item in rerank_res.available_lanes}
        enriched: list[dict[str, Any]] = []
        for slot in final_res.selected_lanes:
            item = rerank_by_id.get(slot.lane_id)
            enriched.append(
                {
                    "rank_pos": slot.rank_pos,
                    "lane_id": slot.lane_id,
                    "distance_m": slot.distance_m,
                    "bow_type": slot.bow_type,
                    "final_score": round(item.final_score, 8) if item else round(slot.calibrated_prob, 8),
                    "base_prob": round(item.base_prob, 8) if item else None,
                    "freshness_factor": round(item.freshness_factor, 6) if item else None,
                    "peak_boost": round(item.peak_boost, 6) if item else None,
                    "is_substitute": slot.lane_id not in first_ids,
                    "quota_bucket_satisfied": slot.quota_bucket_satisfied,
                    "diversity_relaxed": slot.diversity_relaxed,
                }
            )
        return {
            "selected_lanes": enriched,
            "quota_report": final_res.quota_report.to_dict(),
            "achieved_by_distance": {str(k): v for k, v in final_res.achieved_by_distance.items()},
            "consecutive_distance_violations": final_res.consecutive_distance_violations,
            "consecutive_bow_violations": final_res.consecutive_bow_violations,
            "diagnostics": list(final_res.diagnostics),
        }

    def _build_booking_receipt(
        self,
        edition: PolicyEdition,
        sanitized: Any,
        first_batch_res: DiversifiedRankingResult,
        final_res: DiversifiedRankingResult,
        rerank_res: Any,
        distance_weights: dict[str, Any],
    ) -> dict[str, Any]:
        """Reconcile the booking receipt against the finalized lineup (终榜对账).

        Lists substitutes (backfilled lanes paired with the dropped first-batch lane
        they replace), per-distance quota gaps against the original top_k allocation,
        and churn metrics describing how much the closure forced the lineup to change.
        """
        first_slots = list(first_batch_res.selected_lanes)
        final_slots = list(final_res.selected_lanes)
        first_ids = [slot.lane_id for slot in first_slots]
        final_ids = [slot.lane_id for slot in final_slots]
        first_set = set(first_ids)
        final_set = set(final_ids)
        blocked_by_id = {blk.lane_id: blk for blk in rerank_res.blocked_lanes}

        dropped = [slot for slot in first_slots if slot.lane_id not in final_set]
        substitutes = [slot for slot in final_slots if slot.lane_id not in first_set]

        # Pair each substitute with a dropped first-batch lane, same distance first
        unpaired_dropped = list(dropped)
        substitute_entries: list[dict[str, Any]] = []
        for sub in substitutes:
            pair = next((cand for cand in unpaired_dropped if cand.distance_m == sub.distance_m), None)
            if pair is None and unpaired_dropped:
                pair = unpaired_dropped[0]
            if pair is not None:
                unpaired_dropped.remove(pair)
            blocked = blocked_by_id.get(pair.lane_id) if pair else None
            substitute_entries.append(
                {
                    "lane_id": sub.lane_id,
                    "final_rank": sub.rank_pos,
                    "distance_m": sub.distance_m,
                    "bow_type": sub.bow_type,
                    "replaces_lane_id": pair.lane_id if pair else None,
                    "replaces_blocked": blocked is not None,
                    "replaces_reason": (
                        "MAINT_WINDOW_BLOCKED"
                        if blocked is not None
                        else ("OUTSCORED_AFTER_RERANK" if pair else "")
                    ),
                }
            )

        dropped_entries = [
            {
                "lane_id": slot.lane_id,
                "distance_m": slot.distance_m,
                "bow_type": slot.bow_type,
                "was_blocked": slot.lane_id in blocked_by_id,
            }
            for slot in dropped
        ]

        # Quota gaps reconcile against the ORIGINAL top_k allocation, not a shrunk one
        original_alloc = allocate_distance_quotas(sanitized.top_k, distance_weights).allocated_by_distance
        quota_gaps = [
            {
                "distance_m": dist,
                "allocated": alloc,
                "achieved": final_res.achieved_by_distance.get(dist, 0),
                "gap": max(0, alloc - final_res.achieved_by_distance.get(dist, 0)),
            }
            for dist, alloc in sorted(original_alloc.items())
        ]

        first_pos = {lane_id: idx for idx, lane_id in enumerate(first_ids)}
        kept = [lane_id for lane_id in final_ids if lane_id in first_set]
        reordered = sum(
            1 for idx, lane_id in enumerate(final_ids) if lane_id in first_set and first_pos[lane_id] != idx
        )
        changed_slots = sum(
            1
            for idx in range(max(len(first_ids), len(final_ids)))
            if (final_ids[idx] if idx < len(final_ids) else None)
            != (first_ids[idx] if idx < len(first_ids) else None)
        )

        return {
            "request_id": sanitized.request_id,
            "policy_version": edition.version,
            "config_hash": edition.config_hash,
            "slot_start_utc": sanitized.slot_start_utc.isoformat().replace("+00:00", "Z"),
            "slot_end_utc": sanitized.slot_end_utc.isoformat().replace("+00:00", "Z"),
            "final_lane_ids": final_ids,
            "first_batch_lane_ids": first_ids,
            "bookable_lane_ids": [item.lane_id for item in rerank_res.available_lanes],
            "blocked_lane_ids": [blk.lane_id for blk in rerank_res.blocked_lanes],
            "substitutes": substitute_entries,
            "dropped_first_batch": dropped_entries,
            "quota_gaps": quota_gaps,
            "churn": {
                "changed_slots": changed_slots,
                "kept": len(kept),
                "reordered": reordered,
                "substitutes": len(substitutes),
                "dropped": len(dropped),
            },
            "diagnostics": sorted(
                set(
                    list(first_batch_res.diagnostics)
                    + list(final_res.diagnostics)
                    + list(rerank_res.diagnostics)
                )
            ),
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
