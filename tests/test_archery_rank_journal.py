"""Unit tests for archery_rank_journal module."""

import json
from pathlib import Path
import tempfile
import unittest

from archery_range_rank.archery_rank_journal import ArcheryRankJournalService
from archery_range_rank.target_maint_rerank import (
    BlockedMaintenanceLane,
    MaintRerankResult,
    RerankedLaneItem,
)
from archery_range_rank.wal_store import WalDatabase


def _sample_rerank_result(req_id: str = "REQ-J1", cfg_hash: str = "hash-v1") -> MaintRerankResult:
    return MaintRerankResult(
        request_id=req_id,
        config_hash=cfg_hash,
        slot_start_utc="2026-12-06T11:00:00Z",
        slot_end_utc="2026-12-06T12:00:00Z",
        is_peak_slot=True,
        available_lanes=(
            RerankedLaneItem(1, "L-18-B2", 18, "recurve", 0.52, 0.96, 0.18, 0.60),
        ),
        blocked_lanes=(
            BlockedMaintenanceLane(
                "L-18-B1",
                "MW-201",
                "2026-12-06T11:00:00Z",
                "2026-12-06T12:00:00Z",
                "常规换靶芯",
            ),
        ),
    )


class TestArcheryRankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = WalDatabase(Path(self.tmp_dir.name) / "journal.sqlite3")
        self.journal = ArcheryRankJournalService(self.db, active_config_hash="hash-v1")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_record_decision_and_hash_chain_verification(self) -> None:
        r1 = self.journal.record_decision(_sample_rerank_result("REQ-1"))
        r2 = self.journal.record_decision(_sample_rerank_result("REQ-2"))
        self.assertEqual(r2.prev_entry_hash, r1.entry_hash)
        report = self.journal.verify_chain()
        self.assertTrue(report.valid)
        self.assertEqual(report.checked_count, 2)

    def test_tampering_ledger_payload_detected_by_verify_chain(self) -> None:
        self.journal.record_decision(_sample_rerank_result("REQ-1"))
        self.journal.record_decision(_sample_rerank_result("REQ-2"))
        with self.db.immediate_transaction() as conn:
            conn.execute(
                "UPDATE rank_journal_entries SET payload_json = '{\"tampered\":true}' WHERE seq_id = 1;"
            )
        report = self.journal.verify_chain()
        self.assertFalse(report.valid)
        self.assertEqual(report.broken_seq_id, 1)

    def test_atomic_os_replace_export_leaves_no_temp_files(self) -> None:
        self.journal.record_decision(_sample_rerank_result("REQ-EXP"))
        out_path = Path(self.tmp_dir.name) / "nested" / "journal_snapshot.json"
        summary = self.journal.export_atomic_json(out_path)
        self.assertTrue(out_path.is_file())
        self.assertEqual(summary.entry_count, 1)
        self.assertTrue(summary.chain_valid)
        leftover_tmps = list(out_path.parent.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(parsed["entry_count"], 1)

    def test_config_hash_invalidation_evicts_view_cache(self) -> None:
        self.journal.record_decision(_sample_rerank_result("REQ-C"))
        self.assertIsNotNone(self.journal.get_by_request("REQ-C", "hash-v1"))
        self.assertEqual(self.journal.cache_size(), 1)

        evicted = self.journal.invalidate_for_config("hash-v2", reason="policy_bump")
        self.assertEqual(evicted, 1)
        self.assertEqual(self.journal.cache_size(), 0)
        self.assertIsNone(self.journal.get_by_request("REQ-C"))

    def test_ood_rejection_persisted_with_reason_code(self) -> None:
        empty_res = MaintRerankResult(
            request_id="REQ-OOD",
            config_hash="hash-v1",
            slot_start_utc="2026-12-06T11:00:00Z",
            slot_end_utc="2026-12-06T12:00:00Z",
            is_peak_slot=False,
            available_lanes=(),
            blocked_lanes=(),
        )
        rec = self.journal.record_decision(
            empty_res,
            is_ood_rejected=True,
            rejection_reason="OOD_UNSUPPORTED_BOW_SPEC",
        )
        self.assertTrue(rec.is_ood_rejected)
        self.assertEqual(rec.rejection_reason, "OOD_UNSUPPORTED_BOW_SPEC")
        self.assertEqual(rec.ranked_lane_ids, ())

    def test_list_entries_returns_newest_first(self) -> None:
        self.journal.record_decision(_sample_rerank_result("REQ-A"))
        self.journal.record_decision(_sample_rerank_result("REQ-B"))
        entries = self.journal.list_entries(limit=10)
        self.assertEqual([e.request_id for e in entries], ["REQ-B", "REQ-A"])


if __name__ == "__main__":
    unittest.main()
