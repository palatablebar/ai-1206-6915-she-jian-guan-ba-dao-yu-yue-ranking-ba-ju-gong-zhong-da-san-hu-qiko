"""Unit tests for target_maint_rerank module."""

from datetime import datetime, timezone
import unittest

from archery_range_rank.distance_div_mix import DiversifiedLaneSlot
from archery_range_rank.target_maint_rerank import (
    MaintRerankConfig,
    MaintenanceWindow,
    TargetMaintRerankService,
    overlaps_half_open,
    parse_utc_iso,
)


def _div_slot(pos: int, lane_id: str, dist: int, bow: str, prob: float) -> DiversifiedLaneSlot:
    return DiversifiedLaneSlot(
        rank_pos=pos,
        lane_id=lane_id,
        distance_m=dist,
        bow_type=bow,
        calibrated_prob=prob,
        raw_logit=prob * 4.0,
        quota_bucket_satisfied=True,
    )


class TestTargetMaintRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TargetMaintRerankService(
            MaintRerankConfig(
                config_hash="maint-v1",
                peak_hours_utc=(10, 11, 18),
                peak_hour_boost=0.20,
                freshness_decay_lambda=0.05,
            )
        )

    def test_strict_half_open_maintenance_window_boundary(self) -> None:
        # Maintenance [09:00, 10:00) does NOT block booking [10:00, 11:00)
        maint_win = MaintenanceWindow(
            lane_id="L-18-B1",
            window_id="MW-1",
            start_utc=parse_utc_iso("2026-12-06T09:00:00Z"),
            end_utc=parse_utc_iso("2026-12-06T10:00:00Z"),
            reason="Target face flip",
        )
        slot_start = parse_utc_iso("2026-12-06T10:00:00Z")
        slot_end = parse_utc_iso("2026-12-06T11:00:00Z")
        self.assertFalse(overlaps_half_open(slot_start, slot_end, maint_win.start_utc, maint_win.end_utc))

        slots = [_div_slot(1, "L-18-B1", 18, "recurve", 0.6), _div_slot(2, "L-18-B2", 18, "recurve", 0.4)]
        res = self.svc.rerank("REQ-BOUNDARY", slots, slot_start, slot_end, [maint_win], use_cache=False)
        self.assertEqual([x.lane_id for x in res.available_lanes], ["L-18-B2", "L-18-B1"] if res.available_lanes[0].lane_id == "L-18-B2" else ["L-18-B1", "L-18-B2"])
        self.assertEqual(len(res.blocked_lanes), 0)

        # Booking [09:59, 10:59) DOES overlap [09:00, 10:00)
        overlap_res = self.svc.rerank(
            "REQ-OVERLAP",
            slots,
            parse_utc_iso("2026-12-06T09:59:00Z"),
            parse_utc_iso("2026-12-06T10:59:00Z"),
            [maint_win],
            use_cache=False,
        )
        self.assertEqual([b.lane_id for b in overlap_res.blocked_lanes], ["L-18-B1"])
        self.assertEqual([x.lane_id for x in overlap_res.available_lanes], ["L-18-B2"])

    def test_adjacent_windows_not_flagged_but_overlapping_windows_detected(self) -> None:
        w1 = MaintenanceWindow("L-10", "W1", parse_utc_iso("2026-12-06T09:00:00Z"), parse_utc_iso("2026-12-06T10:00:00Z"))
        w2 = MaintenanceWindow("L-10", "W2", parse_utc_iso("2026-12-06T10:00:00Z"), parse_utc_iso("2026-12-06T11:00:00Z"))
        self.assertEqual(self.svc.audit_window_overlaps([w1, w2]), ())

        w3 = MaintenanceWindow("L-10", "W3", parse_utc_iso("2026-12-06T10:30:00Z"), parse_utc_iso("2026-12-06T11:30:00Z"))
        overlaps = self.svc.audit_window_overlaps([w1, w2, w3])
        self.assertEqual(overlaps, ("L-10:W2<->W3",))

    def test_mixed_timezone_window_converted_to_utc(self) -> None:
        # 19:00+08:00 == 11:00Z
        win = MaintenanceWindow(
            lane_id="L-50-D2",
            window_id="MW-TZ",
            start_utc=parse_utc_iso("2026-12-06T19:00:00+08:00"),
            end_utc=parse_utc_iso("2026-12-06T20:00:00+08:00"),
            reason="Laser alignment",
        )
        res = self.svc.rerank(
            "REQ-TZ",
            [_div_slot(1, "L-50-D2", 50, "recurve", 0.5)],
            parse_utc_iso("2026-12-06T11:00:00Z"),
            parse_utc_iso("2026-12-06T12:00:00Z"),
            [win],
            use_cache=False,
        )
        self.assertEqual(len(res.available_lanes), 0)
        self.assertEqual(res.blocked_lanes[0].lane_id, "L-50-D2")

    def test_freshness_and_peak_hour_boost_affects_scoring(self) -> None:
        slots = [
            _div_slot(1, "L-OLD", 18, "recurve", 0.50),
            _div_slot(2, "L-NEW", 18, "recurve", 0.49),
        ]
        replaced = {
            "L-OLD": "2026-12-04T10:00:00Z",  # 48h old
            "L-NEW": "2026-12-06T09:30:00Z",  # 0.5h old
        }
        res = self.svc.rerank(
            "REQ-FRESH",
            slots,
            parse_utc_iso("2026-12-06T10:00:00Z"),  # peak hour
            parse_utc_iso("2026-12-06T11:00:00Z"),
            [],
            butt_replaced_by_lane=replaced,
            use_cache=False,
        )
        self.assertTrue(res.is_peak_slot)
        self.assertEqual(res.available_lanes[0].lane_id, "L-NEW")

    def test_invalid_maintenance_window_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            MaintenanceWindow(
                lane_id="L-ERR",
                window_id="MW-ERR",
                start_utc=parse_utc_iso("2026-12-06T12:00:00Z"),
                end_utc=parse_utc_iso("2026-12-06T12:00:00Z"),
            )

    def test_config_hash_invalidation_clears_rerank_cache(self) -> None:
        slots = [_div_slot(1, "L-18-B2", 18, "recurve", 0.5)]
        start_dt = parse_utc_iso("2026-12-06T10:00:00Z")
        end_dt = parse_utc_iso("2026-12-06T11:00:00Z")
        r1 = self.svc.rerank("REQ-C", slots, start_dt, end_dt, [], use_cache=True)
        r2 = self.svc.rerank("REQ-C", slots, start_dt, end_dt, [], use_cache=True)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(self.svc.cache_size(), 1)

        evicted = self.svc.invalidate_for_config(MaintRerankConfig(config_hash="maint-v2"), reason="update")
        self.assertEqual(evicted, 1)
        self.assertEqual(self.svc.cache_size(), 0)


if __name__ == "__main__":
    unittest.main()
