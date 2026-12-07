"""Data contracts for policy versioning, optimistic locking, and cache invalidation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StalePolicyVersionError(RuntimeError):
    """Raised when a policy publish or rollback carries an outdated expected_version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.code = "STALE_VERSION_CONFLICT"
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"{self.code}: expected active version {expected_version}, but found {actual_version}"
        )


@dataclass(frozen=True)
class PolicyEdition:
    """Immutable snapshot of a stored range ranking & maintenance policy version."""

    version: int
    policy_name: str
    config_hash: str
    payload: dict[str, Any]
    created_at_utc: str
    author: str
    note: str
    is_active: bool
    rollback_from_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy edition to JSON-ready dict."""
        return {
            "version": self.version,
            "policy_name": self.policy_name,
            "config_hash": self.config_hash,
            "payload": self.payload,
            "created_at_utc": self.created_at_utc,
            "author": self.author,
            "note": self.note,
            "is_active": self.is_active,
            "rollback_from_version": self.rollback_from_version,
        }


@dataclass(frozen=True)
class InvalidationBroadcastReceipt:
    """Audit record of cross-module cache invalidation triggered by policy change."""

    from_version: int
    to_version: int
    old_hash: str
    new_hash: str
    invalidated_modules: tuple[str, ...]
    evicted_counts: dict[str, int]
    reason: str
    recorded_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize broadcast receipt."""
        return {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "old_hash": self.old_hash,
            "new_hash": self.new_hash,
            "invalidated_modules": list(self.invalidated_modules),
            "evicted_counts": dict(self.evicted_counts),
            "reason": self.reason,
            "recorded_at_utc": self.recorded_at_utc,
        }
