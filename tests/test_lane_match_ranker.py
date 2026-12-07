"""Unit tests for lane_match_ranker module."""

from datetime import datetime, timezone
import math
import unittest

from archery_range_rank.archer_pref_prep import SanitizedArcherRequest
from archery_range_rank.bow_welford_norm import BowWelfordNormService, LaneTelemetry
from archery_range_rank.lane_match_ranker import (
    BatchLaneSlot,
    LaneMatchRankerService,
    RankerConfig,
    compute_expected_calibration_error,
    decimal_logsumexp_reference,
    stable_logsumexp,
    stable_softmax,
)


def _sample_request(
    req_id: str = "REQ-T1",
    bow_type: str = "recurve",
    is_recognized_bow: bool = True,
    distance_m: int = 18,
    draw_weight: float = 34.0,
    weight_out_of_range: bool = False,
) -> SanitizedArcherRequest:
    return SanitizedArcherRequest(
        request_id=req_id,
        archer_id="ARCH-T1",
        bow_type=bow_type,
        is_recognized_bow=is_recognized_bow,
        target_distance_m=distance_m,
        distance_was_defaulted=False,
        draw_weight_lbs=draw_weight,
        draw_weight_out_of_range=weight_out_of_range,
        slot_start_utc=datetime(2026, 12, 6, 11, 0, tzinfo=timezone.utc),
        slot_end_utc=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
        top_k=6,
        lighting_pref="balanced",
        experience_tier="club",
    )


class TestLaneMatchRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.norm_svc = BowWelfordNormService()
        raw_lanes = [
            LaneTelemetry("L-10", 10, "barebow", ("barebow", "recurve"), 800.0, 94.0, 8.8, 0.15),
            LaneTelemetry("L-18", 18, "recurve", ("recurve", "barebow"), 910.0, 97.0, 9.3, 0.10),
            LaneTelemetry("L-30", 30, "compound", ("compound", "recurve"), 760.0, 84.0, 9.1, 0.18),
            LaneTelemetry("L-50", 50, "compound", ("compound",), 680.0, 74.0, 9.4, 0.20),
        ]
        _, self.lanes = self.norm_svc.fit_transform(raw_lanes)
        self.ranker = LaneMatchRankerService(RankerConfig(config_hash="cfg-v1", temperature=1.45))

    def test_extreme_logits_shifted_logsumexp_precision(self) -> None:
        for extreme_vec in ([500.0, 498.5, -500.0], [-500.0, -499.0, -505.0], [720.0, 719.2, 718.0]):
            approx = stable_logsumexp(extreme_vec, temperature=1.45)
            oracle = float(decimal_logsumexp_reference(extreme_vec, temperature=1.45))
            self.assertTrue(math.isfinite(approx))
            self.assertLess(abs(approx - oracle), 1e-6)
            probs = stable_softmax(extreme_vec, temperature=1.45)
            self.assertAlmostEqual(sum(probs), 1.0, places=9)
            self.assertTrue(all(math.isfinite(p) for p in probs))

    def test_all_masked_softmax_returns_zeros_without_nan(self) -> None:
        probs = stable_softmax([10.0, -20.0, 5.0], mask=[False, False, False], temperature=1.5)
        self.assertEqual(probs, [0.0, 0.0, 0.0])

    def test_temperature_calibration_and_ood_free_energy_rejection(self) -> None:
        # Verify temperature scaling lowers ECE on overconfident logits (empirical accuracy = 75%)
        raw_logits_list = [
            [3.2, 0.0],
            [3.2, 0.0],
            [3.2, 0.0],
            [3.2, 0.0],
            [3.0, 0.0],
            [3.0, 0.0],
            [3.0, 0.0],
            [3.0, 0.0],
        ]
        labels = [1, 1, 1, 0, 1, 1, 1, 0]
        uncalibrated_conf = [stable_softmax(lg, temperature=0.4)[0] for lg in raw_logits_list]
        calibrated_conf = [stable_softmax(lg, temperature=2.8)[0] for lg in raw_logits_list]
        ece_raw = compute_expected_calibration_error(uncalibrated_conf, labels, num_bins=5)
        ece_cal = compute_expected_calibration_error(calibrated_conf, labels, num_bins=5)
        self.assertLess(ece_cal, ece_raw)

        # Verify unknown bow triggers OOD rejection
        ood_req = _sample_request(
            req_id="REQ-OOD-BOW",
            bow_type="heavy_crossbow",
            is_recognized_bow=False,
            draw_weight=160.0,
            weight_out_of_range=True,
        )
        ood_res = self.ranker.score_single(ood_req, self.lanes, use_cache=False)
        self.assertTrue(ood_res.is_ood)
        self.assertEqual(ood_res.rejection_reason, "OOD_UNSUPPORTED_BOW_SPEC")

        # Verify flat low-evidence logits trigger Helmholtz free energy OOD rejection
        low_slots = [BatchLaneSlot(lane_features=nf, is_padding=False, raw_logit_override=-3.5) for nf in self.lanes]
        flat_res = self.ranker.score_slots(_sample_request(req_id="REQ-FLAT"), low_slots, use_cache=False)
        self.assertTrue(flat_res.is_ood)
        self.assertEqual(flat_res.rejection_reason, "OOD_FREE_ENERGY_EXCEEDED")

    def test_batch_invariance_with_dynamic_padding(self) -> None:
        req_a = _sample_request(req_id="REQ-BATCH-A", bow_type="recurve", distance_m=18)
        req_b = _sample_request(req_id="REQ-BATCH-B", bow_type="compound", distance_m=50, draw_weight=55.0)

        single_a = self.ranker.score_single(req_a, self.lanes[:3], use_cache=False)
        single_b = self.ranker.score_single(req_b, self.lanes, use_cache=False)

        padded_a = [BatchLaneSlot(lane_features=nf, is_padding=False) for nf in self.lanes[:3]] + [
            BatchLaneSlot(lane_features=None, is_padding=True, raw_logit_override=999.0) for _ in range(5)
        ]
        padded_b = [BatchLaneSlot(lane_features=nf, is_padding=False) for nf in self.lanes] + [
            BatchLaneSlot(lane_features=None, is_padding=True, raw_logit_override=-999.0) for _ in range(4)
        ]
        batch_out = self.ranker.score_batch([(req_a, padded_a), (req_b, padded_b)], use_cache=False)

        self.assertLess(abs(batch_out[0].free_energy - single_a.free_energy), 1e-10)
        self.assertLess(abs(batch_out[1].free_energy - single_b.free_energy), 1e-10)
        for sa, ba in zip(single_a.scores, batch_out[0].scores):
            self.assertEqual(sa.lane_id, ba.lane_id)
            self.assertLess(abs(sa.calibrated_prob - ba.calibrated_prob), 1e-10)

    def test_cache_hit_and_config_hash_invalidation(self) -> None:
        req = _sample_request(req_id="REQ-CACHE")
        first = self.ranker.score_single(req, self.lanes, use_cache=True)
        second = self.ranker.score_single(req, self.lanes, use_cache=True)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(self.ranker.cache_size(), 1)

        evicted = self.ranker.invalidate_for_config(RankerConfig(config_hash="cfg-v2", temperature=1.8), reason="update")
        self.assertEqual(evicted, 1)
        self.assertEqual(self.ranker.cache_size(), 0)
        third = self.ranker.score_single(req, self.lanes, use_cache=True)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "cfg-v2")

    def test_empty_candidates_handled_gracefully(self) -> None:
        res = self.ranker.score_single(_sample_request(req_id="REQ-EMPTY"), [], use_cache=False)
        self.assertTrue(res.is_ood)
        self.assertEqual(res.rejection_reason, "EMPTY_VALID_CANDIDATES")
        self.assertEqual(res.scores, ())


if __name__ == "__main__":
    unittest.main()
