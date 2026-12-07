"""Unit tests for range_policy_vault module."""

from pathlib import Path
import tempfile
import unittest

from archery_range_rank.archery_rank_journal import ArcheryRankJournalService
from archery_range_rank.lane_match_ranker import LaneMatchRankerService
from archery_range_rank.range_policy_vault import (
    RangePolicyVaultService,
    StalePolicyVersionError,
)
from archery_range_rank.target_maint_rerank import TargetMaintRerankService
from archery_range_rank.wal_store import WalDatabase


def _base_policy(temp: float = 1.45) -> dict:
    return {
        "policy_name": "test-range-policy",
        "temperature": temp,
        "ood_energy_threshold": -1.8,
        "distance_quotas": {"10": "0.20", "18": "0.35", "30": "0.25", "50": "0.20"},
        "peak_hours_utc": [10, 11, 18],
        "peak_hour_boost": 0.18,
    }


class TestRangePolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "vault_test.sqlite3"
        self.db = WalDatabase(self.db_path)
        self.ranker = LaneMatchRankerService()
        self.reranker = TargetMaintRerankService()
        self.journal = ArcheryRankJournalService(self.db)
        self.vault = RangePolicyVaultService(
            self.db,
            ranker=self.ranker,
            reranker=self.reranker,
            journal=self.journal,
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_sqlite_wal_mode_enabled(self) -> None:
        self.assertEqual(self.db.journal_mode().lower(), "wal")

    def test_bootstrap_idempotent_at_version_one(self) -> None:
        ed1 = self.vault.bootstrap_default(_base_policy())
        ed2 = self.vault.bootstrap_default(_base_policy(temp=2.0))
        self.assertEqual(ed1.version, 1)
        self.assertEqual(ed2.version, 1)
        self.assertEqual(ed1.config_hash, ed2.config_hash)

    def test_wal_optimistic_lock_rejects_stale_commit(self) -> None:
        v1 = self.vault.bootstrap_default(_base_policy())
        v2, _ = self.vault.publish_policy(_base_policy(temp=1.8), expected_version=v1.version, note="bump temp")
        self.assertEqual(v2.version, 2)

        with self.assertRaises(StalePolicyVersionError) as ctx:
            self.vault.publish_policy(_base_policy(temp=2.5), expected_version=1, note="stale write")
        self.assertEqual(ctx.exception.code, "STALE_VERSION_CONFLICT")
        self.assertEqual(self.vault.get_active_edition().version, 2)

    def test_rollback_creates_monotonic_version_and_records_source(self) -> None:
        v1 = self.vault.bootstrap_default(_base_policy(temp=1.45))
        v2, _ = self.vault.publish_policy(_base_policy(temp=2.2), expected_version=1)
        v3, receipt = self.vault.rollback_policy(target_version=1, expected_version=v2.version, note="revert")
        self.assertEqual(v3.version, 3)
        self.assertEqual(v3.rollback_from_version, 1)
        self.assertEqual(v3.config_hash, v1.config_hash)
        self.assertEqual(receipt.from_version, 2)
        self.assertEqual(receipt.to_version, 3)

    def test_publish_broadcasts_invalidation_to_three_downstream_modules(self) -> None:
        v1 = self.vault.bootstrap_default(_base_policy(temp=1.45))
        self.ranker._cache[(v1.config_hash, "req-1")] = object()  # type: ignore[assignment]
        self.reranker._cache[(v1.config_hash, "req-1")] = object()  # type: ignore[assignment]
        self.journal._view_cache[(v1.config_hash, "req-1")] = object()  # type: ignore[assignment]

        v2, receipt = self.vault.publish_policy(_base_policy(temp=1.9), expected_version=1)
        self.assertEqual(
            receipt.invalidated_modules,
            ("lane_match_ranker", "target_maint_rerank", "archery_rank_journal"),
        )
        self.assertEqual(receipt.evicted_counts["lane_match_ranker"], 1)
        self.assertEqual(receipt.evicted_counts["target_maint_rerank"], 1)
        self.assertEqual(receipt.evicted_counts["archery_rank_journal"], 1)
        self.assertEqual(self.ranker.config.config_hash, v2.config_hash)
        self.assertEqual(self.reranker.config.config_hash, v2.config_hash)
        self.assertEqual(self.journal.active_config_hash, v2.config_hash)

    def test_invalid_policy_payload_rejected_without_mutating_state(self) -> None:
        self.vault.bootstrap_default(_base_policy())
        with self.assertRaises(ValueError):
            self.vault.publish_policy({"temperature": -1.0, "distance_quotas": {"18": "1.0"}}, expected_version=1)
        self.assertEqual(self.vault.get_active_edition().version, 1)


if __name__ == "__main__":
    unittest.main()
