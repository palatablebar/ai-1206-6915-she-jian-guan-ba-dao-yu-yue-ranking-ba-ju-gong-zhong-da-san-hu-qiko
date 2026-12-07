"""Unit tests for archer_pref_prep module."""

from datetime import datetime, timezone
import unittest

from archery_range_rank.archer_pref_prep import (
    ArcherPrefPrepService,
    RawArcherRequest,
)


class TestArcherPrefPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ArcherPrefPrepService(
            default_reference_utc=datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)
        )

    def test_chinese_bow_aliases_and_distance_suffix_mapped(self) -> None:
        req = RawArcherRequest(
            request_id="REQ-1",
            archer_id="ARCH-11",
            bow_type="竞技反曲弓",
            target_distance_m="30米",
            draw_weight_lbs="38lbs",
            preferred_slot_start="2026-12-06T12:00:00Z",
            preferred_slot_end="2026-12-06T13:00:00Z",
        )
        out = self.svc.prepare(req)
        self.assertEqual(out.bow_type, "recurve")
        self.assertTrue(out.is_recognized_bow)
        self.assertEqual(out.target_distance_m, 30)
        self.assertEqual(out.draw_weight_lbs, 38.0)
        self.assertFalse(out.draw_weight_out_of_range)

    def test_nfkc_fullwidth_and_zero_width_characters_cleaned(self) -> None:
        req = RawArcherRequest(
            archer_id="  ＡＲＣＨ－８８\u200b ",
            bow_type="Ｒｅｃｕｒｖｅ",
            target_distance_m="１８ｍ",
            draw_weight_lbs="３４",
        )
        out = self.svc.prepare(req)
        self.assertEqual(out.archer_id, "ARCH-88")
        self.assertEqual(out.bow_type, "recurve")
        self.assertEqual(out.target_distance_m, 18)
        self.assertEqual(out.draw_weight_lbs, 34.0)

    def test_null_sentinels_fall_back_to_bow_defaults(self) -> None:
        req = RawArcherRequest(
            archer_id="-",
            bow_type="传统光弓",
            target_distance_m="N/A",
            draw_weight_lbs="未知",
        )
        out = self.svc.prepare(req)
        self.assertEqual(out.archer_id, "ARCH-GUEST")
        self.assertEqual(out.bow_type, "barebow")
        self.assertEqual(out.target_distance_m, 10)
        self.assertTrue(out.distance_was_defaulted)
        self.assertEqual(out.draw_weight_lbs, 28.0)

    def test_unrecognized_bow_and_extreme_draw_weight_flagged(self) -> None:
        req = RawArcherRequest(
            archer_id="ARCH-X",
            bow_type="重型机械弩",
            target_distance_m="120m",
            draw_weight_lbs=160.0,
        )
        out = self.svc.prepare(req)
        self.assertFalse(out.is_recognized_bow)
        self.assertTrue(out.draw_weight_out_of_range)
        codes = {d.code for d in out.diagnostics}
        self.assertIn("UNRECOGNIZED_BOW_TYPE", codes)
        self.assertIn("DRAW_WEIGHT_OUT_OF_RANGE", codes)

    def test_timezone_offset_normalized_to_utc(self) -> None:
        req = RawArcherRequest(
            archer_id="ARCH-TZ",
            bow_type="复合弓",
            target_distance_m=50,
            preferred_slot_start="2026-12-06T18:00:00+08:00",
            preferred_slot_end="2026-12-06T19:00:00+08:00",
        )
        out = self.svc.prepare(req)
        self.assertEqual(out.slot_start_utc, datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc))
        self.assertEqual(out.slot_end_utc, datetime(2026, 12, 6, 11, 0, tzinfo=timezone.utc))

    def test_non_standard_distance_snaps_and_kg_weight_converts(self) -> None:
        req = RawArcherRequest(
            archer_id="ARCH-SNAP",
            bow_type="compound",
            target_distance_m="25m",
            draw_weight_lbs="20kg",
            top_k=99,
        )
        out = self.svc.prepare(req)
        self.assertEqual(out.target_distance_m, 30)
        self.assertAlmostEqual(out.draw_weight_lbs, 44.09, places=2)
        self.assertEqual(out.top_k, 20)


if __name__ == "__main__":
    unittest.main()
