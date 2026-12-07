"""Data contracts for ranking journal ledger, hash chain verification, and atomic JSON export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class JournalEntryRecord:
    """Single hash-chained ranking & maintenance interception ledger record."""

    seq_id: int
    entry_id: str
    request_id: str
    config_hash: str
    prev_entry_hash: str
    entry_hash: str
    ranked_lane_ids: tuple[str, ...]
    blocked_lane_ids: tuple[str, ...]
    is_ood_rejected: bool
    rejection_reason: str
    created_at_utc: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize journal entry record."""
        return {
            "seq_id": self.seq_id,
            "entry_id": self.entry_id,
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "prev_entry_hash": self.prev_entry_hash,
            "entry_hash": self.entry_hash,
            "ranked_lane_ids": list(self.ranked_lane_ids),
            "blocked_lane_ids": list(self.blocked_lane_ids),
            "is_ood_rejected": self.is_ood_rejected,
            "rejection_reason": self.rejection_reason,
            "created_at_utc": self.created_at_utc,
            "payload": self.payload,
        }


@dataclass(frozen=True)
class JournalVerifyReport:
    """Result of verifying full SHA-256 hash chain integrity across journal records."""

    valid: bool
    checked_count: int
    broken_seq_id: int | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize chain verification report."""
        return {
            "valid": self.valid,
            "checked_count": self.checked_count,
            "broken_seq_id": self.broken_seq_id,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class JournalExportSummary:
    """Summary returned after atomic os.replace JSON export."""

    export_path: str
    entry_count: int
    active_config_hash: str
    chain_valid: bool
    snapshot_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize export summary."""
        return {
            "export_path": self.export_path,
            "entry_count": self.entry_count,
            "active_config_hash": self.active_config_hash,
            "chain_valid": self.chain_valid,
            "snapshot_sha256": self.snapshot_sha256,
        }
