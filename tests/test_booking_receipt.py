"""End-to-end tests for bookable lane lists, backfill substitutes, feasibility upkeep,
policy rollback reranking, and booking receipt reconciliation."""

from pathlib import Path
import tempfile
import unittest

from archery_range_rank.ranker_flow import ArcheryRankingPipeline
from archery_range_rank.target_maint_rerank import MaintenanceWindow, parse_utc_iso

OPEN_SLOT_REQ = {
    "request_id": "REQ-BOOK-OPEN",
    "archer_id": "ARCH-201",
    "bow_type": "recurve",
    "target_distance_m": 18,
    "draw_weight_lbs": 34,
    "preferred_slot_start": "2026-12-06T10:00:00Z",  # no seed closures overlap this slot
    "preferred_slot_end": "2026-12-06T11:00:00Z",
    "top_k": 6,
}

CLOSED_SLOT_REQ = {
    "request_id": "REQ-BOOK-CLOSED",
    "archer_id": "ARCH-202",
    "bow_type": "recurve",
    "target_distance_m": 18,
    "draw_weight_lbs": 34,
    "preferred_slot_start": "2026-12-06T11:00:00Z",  # overlaps seed closure MW-201 on L-18-B1
    "preferred_slot_end": "2026-12-06T12:00:00Z",
    "top_k": 6,
}


def _closure(lane_id: str, window_id: str, start: str = "2026-12-06T10:00:00Z", end: str = "2026-12-06T11:00:00Z") -> MaintenanceWindow:
    return MaintenanceWindow(
        lane_id=lane_id,
        window_id=window_id,
        start_utc=parse_utc_iso(start),
        end_utc=parse_utc_iso(end),
        reason="临时封道检修",
    )


class TestBookingReceiptPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.pipeline = ArcheryRankingPipeline(db_path=Path(self.tmp_dir.name) / "booking.sqlite3")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_bookable_lane_list_excludes_current_closures(self) -> None:
        # R1: the reservation interface exposes the post-maintenance bookable lane list
        res = self.pipeline.rank_request(dict(CLOSED_SLOT_REQ), use_cache=False)
        bookable_ids = [item["lane_id"] for item in res["bookable_lanes"]]
        self.assertEqual(len(bookable_ids), 8)
        self.assertNotIn("L-18-B1", bookable_ids)
        self.assertIn("L-18-B1", res["receipt"]["blocked_lane_ids"])
        blocked = {b["lane_id"] for b in res["maintenance_rerank"]["blocked_lanes"]}
        self.assertEqual(blocked, {"L-18-B1"})
        # Final lineup is drawn exclusively from the bookable list
        for item in res["final_lineup"]["selected_lanes"]:
            self.assertIn(item["lane_id"], bookable_ids)

    def test_final_lineup_upholds_quotas_and_window_caps_when_feasible(self) -> None:
        # R4: with all 9 lanes bookable a feasible arrangement exists, so the final
        # lineup must exactly fill distance quotas and respect sliding-window caps
        res = self.pipeline.rank_request(dict(OPEN_SLOT_REQ), use_cache=False)
        lineup = res["final_lineup"]
        self.assertEqual(len(lineup["selected_lanes"]), 6)
        self.assertEqual(lineup["achieved_by_distance"], {"10": 1, "18": 2, "30": 2, "50": 1})
        self.assertEqual(lineup["consecutive_distance_violations"], 0)
        self.assertEqual(lineup["consecutive_bow_violations"], 0)
        for gap in res["receipt"]["quota_gaps"]:
            self.assertEqual(gap["gap"], 0)

    def test_first_batch_shortfall_backfilled_with_substitutes(self) -> None:
        # R3 + R6: when closures gut the first batch, bookable surplus backfills the
        # final lineup and the receipt reconciles every substitute
        baseline = self.pipeline.rank_request(dict(OPEN_SLOT_REQ), use_cache=False)
        first_ids = baseline["receipt"]["first_batch_lane_ids"]
        self.assertEqual(len(first_ids), 6)
        victims = first_ids[:2]

        req = dict(OPEN_SLOT_REQ, request_id="REQ-BOOK-BACKFILL")
        extra = [_closure(victims[0], "MW-T1"), _closure(victims[1], "MW-T2")]
        res = self.pipeline.rank_request(req, extra_windows=extra, use_cache=False)

        receipt = res["receipt"]
        self.assertEqual(receipt["blocked_lane_ids"], victims)
        # Backfilled to full top_k from the bookable surplus
        self.assertEqual(len(res["final_lineup"]["selected_lanes"]), 6)
        self.assertEqual(len(receipt["final_lane_ids"]), 6)
        for victim in victims:
            self.assertNotIn(victim, receipt["final_lane_ids"])
        # Every dropped first-batch lane is paired with exactly one substitute
        self.assertEqual(len(receipt["substitutes"]), len(receipt["dropped_first_batch"]))
        self.assertGreaterEqual(len(receipt["substitutes"]), 2)
        blocked_pairs = [s for s in receipt["substitutes"] if s["replaces_blocked"]]
        self.assertEqual(len(blocked_pairs), 2)
        self.assertEqual({s["replaces_lane_id"] for s in blocked_pairs}, set(victims))
        for sub in blocked_pairs:
            self.assertEqual(sub["replaces_reason"], "MAINT_WINDOW_BLOCKED")
        dropped_blocked = [d for d in receipt["dropped_first_batch"] if d["was_blocked"]]
        self.assertEqual({d["lane_id"] for d in dropped_blocked}, set(victims))
        # Churn metrics quantify how much the closure forced the lineup to change
        self.assertEqual(receipt["churn"]["substitutes"], len(receipt["substitutes"]))
        self.assertEqual(receipt["churn"]["dropped"], len(receipt["dropped_first_batch"]))
        self.assertGreaterEqual(receipt["churn"]["changed_slots"], 2)

    def test_quota_gaps_reported_when_distance_supply_collapses(self) -> None:
        # R6: blocking every 18m lane makes the 18m quota unattainable; the receipt
        # must list the per-distance quota gap against the original top_k allocation
        req = dict(OPEN_SLOT_REQ, request_id="REQ-BOOK-GAP")
        extra = [
            _closure("L-18-B1", "MW-G1"),
            _closure("L-18-B2", "MW-G2"),
            _closure("L-18-B3", "MW-G3"),
        ]
        res = self.pipeline.rank_request(req, extra_windows=extra, use_cache=False)
        receipt = res["receipt"]
        self.assertEqual(len(receipt["final_lane_ids"]), 6)  # backfilled from other distances
        gaps = {g["distance_m"]: g for g in receipt["quota_gaps"]}
        self.assertEqual(gaps[18]["allocated"], 2)
        self.assertEqual(gaps[18]["achieved"], 0)
        self.assertEqual(gaps[18]["gap"], 2)
        self.assertEqual(gaps[10]["gap"], 0)
        self.assertIn("QUOTA_SHORTFALL:18m:2", receipt["diagnostics"])

    def test_policy_switch_then_rollback_reranks_with_current_closures(self) -> None:
        # R5: after publishing a new policy and rolling back, reranking still applies
        # the closures current at request time (never a stale cached lineup)
        first = self.pipeline.rank_request(dict(CLOSED_SLOT_REQ), use_cache=True)
        v1_hash = first["config_hash"]
        self.assertEqual(first["policy_version"], 1)

        new_policy = dict(self.pipeline.policy_vault.get_active_edition().payload)
        new_policy["peak_hour_boost"] = 0.5
        new_policy["temperature"] = 2.0
        v2, _ = self.pipeline.publish_policy(new_policy, expected_version=1, note="bump")
        second = self.pipeline.rank_request(dict(CLOSED_SLOT_REQ), use_cache=True)
        self.assertEqual(second["config_hash"], v2.config_hash)
        self.assertNotEqual(second["config_hash"], v1_hash)

        v3, _ = self.pipeline.rollback_policy(target_version=1, expected_version=2, note="revert")
        self.assertEqual(v3.config_hash, v1_hash)
        third = self.pipeline.rank_request(dict(CLOSED_SLOT_REQ), use_cache=True)
        self.assertEqual(third["policy_version"], 3)
        self.assertEqual(third["config_hash"], v1_hash)
        self.assertFalse(third["maintenance_rerank"]["cache_hit"])
        self.assertIn("L-18-B1", third["receipt"]["blocked_lane_ids"])
        self.assertNotIn("L-18-B1", third["receipt"]["final_lane_ids"])

        # A fresh closure after rollback must be honored immediately
        req = dict(CLOSED_SLOT_REQ, request_id="REQ-BOOK-ROLLBACK-X")
        extra = [
            MaintenanceWindow(
                lane_id="L-30-C1",
                window_id="MW-POST-ROLLBACK",
                start_utc=parse_utc_iso("2026-12-06T11:00:00Z"),
                end_utc=parse_utc_iso("2026-12-06T12:00:00Z"),
                reason="回滚后新增临时封道",
            )
        ]
        fourth = self.pipeline.rank_request(req, extra_windows=extra, use_cache=True)
        self.assertEqual(fourth["config_hash"], v1_hash)
        self.assertIn("L-30-C1", fourth["receipt"]["blocked_lane_ids"])
        self.assertNotIn("L-30-C1", fourth["receipt"]["bookable_lane_ids"])
        self.assertNotIn("L-30-C1", fourth["receipt"]["final_lane_ids"])

    def test_receipt_churn_consistency_and_journal_final_lineup(self) -> None:
        # R2 + R6: churn metrics reconcile with the receipt, and the journal persists
        # the finalized lineup (终榜) together with the receipt for auditing
        res = self.pipeline.rank_request(dict(OPEN_SLOT_REQ), use_cache=False)
        receipt = res["receipt"]
        churn = receipt["churn"]
        self.assertEqual(churn["substitutes"], len(receipt["substitutes"]))
        self.assertEqual(churn["dropped"], len(receipt["dropped_first_batch"]))
        self.assertEqual(churn["kept"] + churn["substitutes"], len(receipt["final_lane_ids"]))
        self.assertEqual(churn["kept"] + churn["dropped"], len(receipt["first_batch_lane_ids"]))

        record = self.pipeline.journal_service.get_by_request("REQ-BOOK-OPEN", res["config_hash"])
        self.assertIsNotNone(record)
        self.assertEqual(list(record.ranked_lane_ids), receipt["final_lane_ids"])
        self.assertEqual(record.payload["final_lane_ids"], receipt["final_lane_ids"])
        self.assertEqual(record.payload["bookable_lane_ids"], receipt["bookable_lane_ids"])
        self.assertEqual(record.payload["receipt"]["quota_gaps"], receipt["quota_gaps"])
        self.assertTrue(self.pipeline.journal_service.verify_chain().valid)


if __name__ == "__main__":
    unittest.main()
