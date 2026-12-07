"""Ranking journal service with hash-chain persistence, config-scoped cache, and atomic os.replace export."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence
import uuid

from archery_range_rank.target_maint_rerank.contracts import MaintRerankResult
from archery_range_rank.wal_store import WalDatabase

from .contracts import (
    JournalEntryRecord,
    JournalExportSummary,
    JournalVerifyReport,
)

GENESIS_HASH = "0" * 64


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _compute_entry_hash(
    entry_id: str,
    request_id: str,
    config_hash: str,
    prev_entry_hash: str,
    payload_json: str,
    created_at_utc: str,
) -> str:
    body = f"{entry_id}|{request_id}|{config_hash}|{prev_entry_hash}|{payload_json}|{created_at_utc}"
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class ArcheryRankJournalService:
    """Appends ranking & maintenance block decisions to SQLite WAL with atomic JSON export."""

    def __init__(self, db: WalDatabase, active_config_hash: str = "default-v1") -> None:
        self.db = db
        self.active_config_hash = active_config_hash
        self._view_cache: dict[tuple[str, str], JournalEntryRecord] = {}
        self.invalidation_count: int = 0
        self.last_invalidation_reason: str = ""

    def invalidate_for_config(self, new_config_hash: str, reason: str = "policy_update") -> int:
        """Evict cached journal projections keyed by older policy config_hash."""
        self.active_config_hash = str(new_config_hash)
        stale_keys = [k for k in self._view_cache if k[0] != self.active_config_hash]
        for key in stale_keys:
            del self._view_cache[key]
        self.invalidation_count += 1
        self.last_invalidation_reason = reason
        return len(stale_keys)

    def record_decision(
        self,
        rerank_result: MaintRerankResult,
        *,
        is_ood_rejected: bool = False,
        rejection_reason: str = "",
        quota_summary: dict[str, Any] | None = None,
        extra_diagnostics: tuple[str, ...] = (),
        final_lane_ids: Sequence[str] | None = None,
        receipt: dict[str, Any] | None = None,
    ) -> JournalEntryRecord:
        """Append a ranking and maintenance-exclusion decision to the hash-chained ledger.

        ``final_lane_ids`` carries the post-maintenance finalized lineup (终榜); when
        omitted, the rerank result's available lanes are used. ``receipt`` embeds the
        booking reconciliation (substitutes, per-distance quota gaps, churn metrics).
        """
        ranked_ids = (
            [str(lane_id) for lane_id in final_lane_ids]
            if final_lane_ids is not None
            else [item.lane_id for item in rerank_result.available_lanes]
        )
        blocked_ids = [blk.lane_id for blk in rerank_result.blocked_lanes]
        payload = {
            "ranked_lane_ids": ranked_ids,
            "blocked_lane_ids": blocked_ids,
            "blocked_details": [blk.to_dict() for blk in rerank_result.blocked_lanes],
            "available_details": [item.to_dict() for item in rerank_result.available_lanes],
            "bookable_lane_ids": [item.lane_id for item in rerank_result.available_lanes],
            "final_lane_ids": ranked_ids,
            "receipt": receipt or {},
            "is_peak_slot": rerank_result.is_peak_slot,
            "is_ood_rejected": is_ood_rejected,
            "rejection_reason": rejection_reason,
            "quota_summary": quota_summary or {},
            "diagnostics": sorted(set(list(rerank_result.diagnostics) + list(extra_diagnostics))),
        }
        payload_json = _canonical_json(payload)
        created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        entry_id = f"JRN-{uuid.uuid4().hex[:12].upper()}"

        with self.db.immediate_transaction() as conn:
            row = conn.execute(
                "SELECT entry_hash FROM rank_journal_entries ORDER BY seq_id DESC LIMIT 1;"
            ).fetchone()
            prev_hash = str(row["entry_hash"]) if row else GENESIS_HASH
            entry_hash = _compute_entry_hash(
                entry_id,
                rerank_result.request_id,
                rerank_result.config_hash,
                prev_hash,
                payload_json,
                created_at,
            )
            cursor = conn.execute(
                """
                INSERT INTO rank_journal_entries (
                    entry_id, request_id, config_hash, prev_entry_hash, entry_hash, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    entry_id,
                    rerank_result.request_id,
                    rerank_result.config_hash,
                    prev_hash,
                    entry_hash,
                    payload_json,
                    created_at,
                ),
            )
            seq_id = int(cursor.lastrowid)

        record = JournalEntryRecord(
            seq_id=seq_id,
            entry_id=entry_id,
            request_id=rerank_result.request_id,
            config_hash=rerank_result.config_hash,
            prev_entry_hash=prev_hash,
            entry_hash=entry_hash,
            ranked_lane_ids=tuple(ranked_ids),
            blocked_lane_ids=tuple(blocked_ids),
            is_ood_rejected=is_ood_rejected,
            rejection_reason=rejection_reason,
            created_at_utc=created_at,
            payload=payload,
        )
        self._view_cache[(rerank_result.config_hash, rerank_result.request_id)] = record
        return record

    def _row_to_record(self, row: Any) -> JournalEntryRecord:
        payload = json.loads(row["payload_json"])
        return JournalEntryRecord(
            seq_id=int(row["seq_id"]),
            entry_id=str(row["entry_id"]),
            request_id=str(row["request_id"]),
            config_hash=str(row["config_hash"]),
            prev_entry_hash=str(row["prev_entry_hash"]),
            entry_hash=str(row["entry_hash"]),
            ranked_lane_ids=tuple(payload.get("ranked_lane_ids", ())),
            blocked_lane_ids=tuple(payload.get("blocked_lane_ids", ())),
            is_ood_rejected=bool(payload.get("is_ood_rejected", False)),
            rejection_reason=str(payload.get("rejection_reason", "")),
            created_at_utc=str(row["created_at_utc"]),
            payload=payload,
        )

    def get_by_request(self, request_id: str, config_hash: str | None = None) -> JournalEntryRecord | None:
        """Fetch latest journal entry for request_id scoped to active or specified config_hash."""
        target_hash = config_hash or self.active_config_hash
        cache_key = (target_hash, request_id)
        if cache_key in self._view_cache:
            return self._view_cache[cache_key]
        with self.db.read_session() as conn:
            row = conn.execute(
                """
                SELECT * FROM rank_journal_entries
                WHERE request_id = ? AND config_hash = ?
                ORDER BY seq_id DESC LIMIT 1;
                """,
                (request_id, target_hash),
            ).fetchone()
        if row is None:
            return None
        record = self._row_to_record(row)
        self._view_cache[cache_key] = record
        return record

    def list_entries(self, limit: int = 50) -> list[JournalEntryRecord]:
        """List recent journal entries ordered newest-first."""
        with self.db.read_session() as conn:
            rows = conn.execute(
                "SELECT * FROM rank_journal_entries ORDER BY seq_id DESC LIMIT ?;",
                (max(1, limit),),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def verify_chain(self) -> JournalVerifyReport:
        """Verify prev_entry_hash linkage and content digests across all rows."""
        with self.db.read_session() as conn:
            rows = conn.execute(
                "SELECT * FROM rank_journal_entries ORDER BY seq_id ASC;"
            ).fetchall()
        expected_prev = GENESIS_HASH
        for idx, row in enumerate(rows):
            seq_id = int(row["seq_id"])
            if str(row["prev_entry_hash"]) != expected_prev:
                return JournalVerifyReport(
                    valid=False,
                    checked_count=idx + 1,
                    broken_seq_id=seq_id,
                    detail=f"prev_entry_hash mismatch at seq_id={seq_id}",
                )
            recomputed = _compute_entry_hash(
                str(row["entry_id"]),
                str(row["request_id"]),
                str(row["config_hash"]),
                str(row["prev_entry_hash"]),
                str(row["payload_json"]),
                str(row["created_at_utc"]),
            )
            if str(row["entry_hash"]) != recomputed:
                return JournalVerifyReport(
                    valid=False,
                    checked_count=idx + 1,
                    broken_seq_id=seq_id,
                    detail=f"entry_hash digest tampered at seq_id={seq_id}",
                )
            expected_prev = recomputed
        return JournalVerifyReport(
            valid=True,
            checked_count=len(rows),
            broken_seq_id=None,
            detail="OK",
        )

    def export_atomic_json(self, target_path: str | Path) -> JournalExportSummary:
        """Write full journal snapshot atomically using temp file + fsync + os.replace."""
        out_path = Path(target_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.db.read_session() as conn:
            rows = conn.execute("SELECT * FROM rank_journal_entries ORDER BY seq_id ASC;").fetchall()
        entries = [self._row_to_record(r).to_dict() for r in rows]
        chain = self.verify_chain()
        snapshot = {
            "active_config_hash": self.active_config_hash,
            "chain_valid": chain.valid,
            "entry_count": len(entries),
            "exported_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "entries": entries,
        }
        serialized = json.dumps(snapshot, ensure_ascii=False, indent=2)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".journal_", suffix=".tmp", dir=str(out_path.parent))
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, out_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return JournalExportSummary(
            export_path=str(out_path),
            entry_count=len(entries),
            active_config_hash=self.active_config_hash,
            chain_valid=chain.valid,
            snapshot_sha256=digest,
        )

    def cache_size(self) -> int:
        """Return count of cached view records."""
        return len(self._view_cache)
