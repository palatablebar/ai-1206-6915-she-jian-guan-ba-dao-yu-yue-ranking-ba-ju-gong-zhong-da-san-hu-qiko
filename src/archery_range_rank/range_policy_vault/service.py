"""SQLite WAL policy vault with BEGIN IMMEDIATE optimistic locking and broadcast invalidation."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any

from archery_range_rank.archery_rank_journal.service import ArcheryRankJournalService
from archery_range_rank.lane_match_ranker.contracts import RankerConfig
from archery_range_rank.lane_match_ranker.service import LaneMatchRankerService
from archery_range_rank.target_maint_rerank.contracts import MaintRerankConfig
from archery_range_rank.target_maint_rerank.service import TargetMaintRerankService
from archery_range_rank.wal_store import WalDatabase

from .contracts import (
    InvalidationBroadcastReceipt,
    PolicyEdition,
    StalePolicyVersionError,
)


def compute_policy_hash(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 fingerprint for a policy payload."""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def validate_policy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate required fields and numeric ranges for range policy."""
    temp = float(payload.get("temperature", 1.45))
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    quotas = payload.get("distance_quotas")
    if not isinstance(quotas, dict) or not quotas:
        raise ValueError("distance_quotas must be a non-empty mapping")
    for k, v in quotas.items():
        int(k)
        if float(v) < 0.0:
            raise ValueError(f"Negative quota weight for distance {k}")
    return dict(payload)


class RangePolicyVaultService:
    """Manages versioned range policies with optimistic locking and downstream invalidation."""

    def __init__(
        self,
        db: WalDatabase,
        ranker: LaneMatchRankerService | None = None,
        reranker: TargetMaintRerankService | None = None,
        journal: ArcheryRankJournalService | None = None,
    ) -> None:
        self.db = db
        self._ranker = ranker
        self._reranker = reranker
        self._journal = journal

    def attach_downstream(
        self,
        ranker: LaneMatchRankerService | None = None,
        reranker: TargetMaintRerankService | None = None,
        journal: ArcheryRankJournalService | None = None,
    ) -> None:
        """Bind downstream services that must be invalidated on policy activation."""
        if ranker is not None:
            self._ranker = ranker
        if reranker is not None:
            self._reranker = reranker
        if journal is not None:
            self._journal = journal

    def _row_to_edition(self, row: Any) -> PolicyEdition:
        return PolicyEdition(
            version=int(row["version"]),
            policy_name=str(row["policy_name"]),
            config_hash=str(row["config_hash"]),
            payload=json.loads(row["payload_json"]),
            created_at_utc=str(row["created_at_utc"]),
            author=str(row["author"]),
            note=str(row["note"]),
            is_active=bool(row["is_active"]),
            rollback_from_version=(
                int(row["rollback_from_version"])
                if row["rollback_from_version"] is not None
                else None
            ),
        )

    def _build_ranker_config(self, edition: PolicyEdition) -> RankerConfig:
        p = edition.payload
        return RankerConfig(
            config_hash=edition.config_hash,
            temperature=float(p.get("temperature", 1.45)),
            ood_energy_threshold=float(p.get("ood_energy_threshold", -1.8)),
            max_raw_logit=float(p.get("max_raw_logit", 500.0)),
            min_evidence_logit=float(p.get("min_evidence_logit", -2.0)),
            supported_bows=tuple(str(b) for b in p.get("supported_bows", ("recurve", "compound", "barebow"))),
        )

    def _build_rerank_config(self, edition: PolicyEdition) -> MaintRerankConfig:
        p = edition.payload
        return MaintRerankConfig(
            config_hash=edition.config_hash,
            peak_hours_utc=tuple(int(h) for h in p.get("peak_hours_utc", (10, 11, 12, 13, 18, 19, 20))),
            peak_hour_boost=float(p.get("peak_hour_boost", 0.18)),
            freshness_decay_lambda=float(p.get("freshness_decay_lambda", 0.015)),
            overtime_guard_minutes=int(p.get("maint_overtime_guard_minutes", 0)),
        )

    def _broadcast_invalidation(
        self,
        from_version: int,
        old_hash: str,
        edition: PolicyEdition,
        reason: str,
    ) -> InvalidationBroadcastReceipt:
        """Invalidate caches across lane_match_ranker, target_maint_rerank, and archery_rank_journal."""
        evicted: dict[str, int] = {}
        modules: list[str] = []

        if self._ranker is not None:
            evicted["lane_match_ranker"] = self._ranker.invalidate_for_config(
                self._build_ranker_config(edition), reason=reason
            )
            modules.append("lane_match_ranker")
        if self._reranker is not None:
            evicted["target_maint_rerank"] = self._reranker.invalidate_for_config(
                self._build_rerank_config(edition), reason=reason
            )
            modules.append("target_maint_rerank")
        if self._journal is not None:
            evicted["archery_rank_journal"] = self._journal.invalidate_for_config(
                edition.config_hash, reason=reason
            )
            modules.append("archery_rank_journal")

        recorded_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self.db.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO policy_invalidation_events (
                    from_version, to_version, old_hash, new_hash,
                    invalidated_modules_json, evicted_counts_json, reason, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    from_version,
                    edition.version,
                    old_hash,
                    edition.config_hash,
                    json.dumps(modules, ensure_ascii=False),
                    json.dumps(evicted, ensure_ascii=False),
                    reason,
                    recorded_at,
                ),
            )
        return InvalidationBroadcastReceipt(
            from_version=from_version,
            to_version=edition.version,
            old_hash=old_hash,
            new_hash=edition.config_hash,
            invalidated_modules=tuple(modules),
            evicted_counts=evicted,
            reason=reason,
            recorded_at_utc=recorded_at,
        )

    def bootstrap_default(
        self,
        default_payload: dict[str, Any],
        author: str = "system",
        note: str = "Initial range policy seed",
    ) -> PolicyEdition:
        """Seed version 1 if no editions exist, then sync downstream services."""
        validated = validate_policy_payload(default_payload)
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        cfg_hash = compute_policy_hash(validated)
        policy_name = str(validated.get("policy_name", "archery-range-standard-v1"))

        with self.db.immediate_transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM policy_editions WHERE is_active = 1 ORDER BY version DESC LIMIT 1;"
            ).fetchone()
            if existing is not None:
                edition = self._row_to_edition(existing)
            else:
                conn.execute(
                    """
                    INSERT INTO policy_editions (
                        version, policy_name, config_hash, payload_json,
                        created_at_utc, author, note, is_active, rollback_from_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, NULL);
                    """,
                    (
                        1,
                        policy_name,
                        cfg_hash,
                        json.dumps(validated, ensure_ascii=False, sort_keys=True),
                        now_utc,
                        author,
                        note,
                    ),
                )
                row = conn.execute("SELECT * FROM policy_editions WHERE version = 1;").fetchone()
                edition = self._row_to_edition(row)

        if self._ranker is not None:
            self._ranker.invalidate_for_config(self._build_ranker_config(edition), reason="bootstrap")
        if self._reranker is not None:
            self._reranker.invalidate_for_config(self._build_rerank_config(edition), reason="bootstrap")
        if self._journal is not None:
            self._journal.invalidate_for_config(edition.config_hash, reason="bootstrap")
        return edition

    def get_active_edition(self) -> PolicyEdition:
        """Return currently active PolicyEdition."""
        with self.db.read_session() as conn:
            row = conn.execute(
                "SELECT * FROM policy_editions WHERE is_active = 1 ORDER BY version DESC LIMIT 1;"
            ).fetchone()
        if row is None:
            raise LookupError("No active policy edition found in vault")
        return self._row_to_edition(row)

    def list_editions(self) -> list[PolicyEdition]:
        """Return all stored policy editions sorted by descending version."""
        with self.db.read_session() as conn:
            rows = conn.execute("SELECT * FROM policy_editions ORDER BY version DESC;").fetchall()
        return [self._row_to_edition(r) for r in rows]

    def publish_policy(
        self,
        new_payload: dict[str, Any],
        expected_version: int,
        author: str = "operator",
        note: str = "Policy update",
    ) -> tuple[PolicyEdition, InvalidationBroadcastReceipt]:
        """Publish a new active edition guarded by BEGIN IMMEDIATE optimistic version check."""
        validated = validate_policy_payload(new_payload)
        new_hash = compute_policy_hash(validated)
        policy_name = str(validated.get("policy_name", "archery-range-policy"))
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        with self.db.immediate_transaction() as conn:
            active_row = conn.execute(
                "SELECT * FROM policy_editions WHERE is_active = 1 ORDER BY version DESC LIMIT 1;"
            ).fetchone()
            if active_row is None:
                raise LookupError("Cannot publish before initial policy bootstrap")
            active_ver = int(active_row["version"])
            old_hash = str(active_row["config_hash"])
            if expected_version != active_ver:
                raise StalePolicyVersionError(expected_version, active_ver)

            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_v FROM policy_editions;").fetchone()
            next_ver = int(max_row["max_v"]) + 1
            conn.execute("UPDATE policy_editions SET is_active = 0 WHERE is_active = 1;")
            conn.execute(
                """
                INSERT INTO policy_editions (
                    version, policy_name, config_hash, payload_json,
                    created_at_utc, author, note, is_active, rollback_from_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, NULL);
                """,
                (
                    next_ver,
                    policy_name,
                    new_hash,
                    json.dumps(validated, ensure_ascii=False, sort_keys=True),
                    now_utc,
                    author,
                    note,
                ),
            )
            row = conn.execute("SELECT * FROM policy_editions WHERE version = ?;", (next_ver,)).fetchone()
            edition = self._row_to_edition(row)

        receipt = self._broadcast_invalidation(active_ver, old_hash, edition, reason=f"publish:v{next_ver}")
        return edition, receipt

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        author: str = "operator",
        note: str = "Policy rollback",
    ) -> tuple[PolicyEdition, InvalidationBroadcastReceipt]:
        """Roll back to a prior edition by creating a monotonic new active version."""
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self.db.immediate_transaction() as conn:
            active_row = conn.execute(
                "SELECT * FROM policy_editions WHERE is_active = 1 ORDER BY version DESC LIMIT 1;"
            ).fetchone()
            if active_row is None:
                raise LookupError("No active policy edition to roll back")
            active_ver = int(active_row["version"])
            old_hash = str(active_row["config_hash"])
            if expected_version != active_ver:
                raise StalePolicyVersionError(expected_version, active_ver)

            target_row = conn.execute(
                "SELECT * FROM policy_editions WHERE version = ?;", (target_version,)
            ).fetchone()
            if target_row is None:
                raise LookupError(f"Target policy version {target_version} does not exist")

            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_v FROM policy_editions;").fetchone()
            next_ver = int(max_row["max_v"]) + 1
            conn.execute("UPDATE policy_editions SET is_active = 0 WHERE is_active = 1;")
            conn.execute(
                """
                INSERT INTO policy_editions (
                    version, policy_name, config_hash, payload_json,
                    created_at_utc, author, note, is_active, rollback_from_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?);
                """,
                (
                    next_ver,
                    str(target_row["policy_name"]),
                    str(target_row["config_hash"]),
                    str(target_row["payload_json"]),
                    now_utc,
                    author,
                    note,
                    target_version,
                ),
            )
            row = conn.execute("SELECT * FROM policy_editions WHERE version = ?;", (next_ver,)).fetchone()
            edition = self._row_to_edition(row)

        receipt = self._broadcast_invalidation(
            active_ver, old_hash, edition, reason=f"rollback:v{target_version}->v{next_ver}"
        )
        return edition, receipt

    def list_invalidation_events(self, limit: int = 20) -> list[InvalidationBroadcastReceipt]:
        """Read recent cross-module invalidation events from SQLite."""
        with self.db.read_session() as conn:
            rows = conn.execute(
                "SELECT * FROM policy_invalidation_events ORDER BY event_id DESC LIMIT ?;",
                (max(1, limit),),
            ).fetchall()
        return [
            InvalidationBroadcastReceipt(
                from_version=int(r["from_version"]),
                to_version=int(r["to_version"]),
                old_hash=str(r["old_hash"]),
                new_hash=str(r["new_hash"]),
                invalidated_modules=tuple(json.loads(r["invalidated_modules_json"])),
                evicted_counts=dict(json.loads(r["evicted_counts_json"])),
                reason=str(r["reason"]),
                recorded_at_utc=str(r["recorded_at_utc"]),
            )
            for r in rows
        ]
