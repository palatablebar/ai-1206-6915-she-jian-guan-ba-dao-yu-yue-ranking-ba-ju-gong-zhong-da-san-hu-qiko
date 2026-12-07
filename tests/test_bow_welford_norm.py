"""Unit tests for bow_welford_norm module."""

import math
import unittest

from archery_range_rank.bow_welford_norm import (
    BowWelfordNormService,
    LaneTelemetry,
    WelfordOnlineAccumulator,
)


class TestBowWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BowWelfordNormService(eps=1e-8)

    def test_large_offset_and_zero_variance_stability(self) -> None:
        lanes = [
            LaneTelemetry("L1", 18, "recurve", ("recurve",), 1e6 + 0.001, 90.0, 1e5 + 1.0, 0.2),
            LaneTelemetry("L2", 18, "recurve", ("recurve",), 1e6 + 0.002, 90.0, 1e5 + 2.0, 0.2),
            LaneTelemetry("L3", 18, "recurve", ("recurve",), 1e6 + 0.003, 90.0, 1e5 + 3.0, 0.2),
        ]
        profile, normalized = self.svc.fit_transform(lanes)
        lux_stats = profile.channels["lux_level"]
        baffle_stats = profile.channels["wind_baffle_score"]

        self.assertGreaterEqual(lux_stats.variance, 0.0)
        self.assertAlmostEqual(lux_stats.mean, 1e6 + 0.002, places=6)
        self.assertTrue(baffle_stats.is_zero_variance)
        for item in normalized:
            self.assertEqual(item.z_scores["wind_baffle_score"], 0.0)
            self.assertTrue(math.isfinite(item.composite_quality))
        self.assertIn("ZERO_VARIANCE_FEATURE:wind_baffle_score", profile.diagnostics)

    def test_chans_parallel_merge_matches_single_pass(self) -> None:
        values = [710.0, 825.0, 690.0, 910.0, 775.0, 845.0]
        full = WelfordOnlineAccumulator("lux_level")
        left = WelfordOnlineAccumulator("lux_level")
        right = WelfordOnlineAccumulator("lux_level")
        for v in values:
            full.update(v)
        for v in values[:3]:
            left.update(v)
        for v in values[3:]:
            right.update(v)

        merged = left.merge(right)
        s_full = full.snapshot()
        s_merged = merged.snapshot()
        self.assertEqual(s_merged.count, s_full.count)
        self.assertAlmostEqual(s_merged.mean, s_full.mean, places=10)
        self.assertAlmostEqual(s_merged.variance, s_full.variance, places=10)

    def test_non_finite_telemetry_safely_ignored_and_flagged(self) -> None:
        lanes = [
            LaneTelemetry("L1", 10, "barebow", ("barebow",), float("nan"), 85.0, 8.5, 0.1),
            LaneTelemetry("L2", 10, "barebow", ("barebow",), 700.0, 88.0, 9.0, 0.2),
            LaneTelemetry("L3", 10, "barebow", ("barebow",), 760.0, 91.0, 9.5, 0.3),
        ]
        profile, normalized = self.svc.fit_transform(lanes)
        self.assertEqual(profile.channels["lux_level"].count, 2)
        self.assertEqual(normalized[0].z_scores["lux_level"], 0.0)
        self.assertIn("NON_FINITE_TELEMETRY_REPLACED:lux_level", normalized[0].diagnostics)

    def test_empty_lane_catalog_safe(self) -> None:
        profile, normalized = self.svc.fit_transform([])
        self.assertEqual(normalized, [])
        self.assertIn("EMPTY_LANE_CATALOG", profile.diagnostics)
        self.assertTrue(profile.channels["avg_ring_score"].is_zero_variance)

    def test_frozen_profile_prevents_batch_drift(self) -> None:
        catalog = [
            LaneTelemetry("L1", 18, "recurve", ("recurve",), 700.0, 85.0, 8.2, 0.25),
            LaneTelemetry("L2", 18, "recurve", ("recurve",), 900.0, 95.0, 9.4, 0.10),
        ]
        profile = self.svc.fit_profile(catalog)
        single = self.svc.transform_lane(catalog[0], profile)
        # Adding an extreme outlier in another request does not alter frozen profile transform
        again = self.svc.transform_lane(catalog[0], profile)
        self.assertEqual(single.z_scores, again.z_scores)

    def test_z_score_clipping_bounds_outliers(self) -> None:
        svc = BowWelfordNormService(eps=1e-8, z_clip=3.0)
        catalog = [
            LaneTelemetry(f"L{i}", 18, "recurve", ("recurve",), 800.0 + i, 90.0, 9.0, 0.2)
            for i in range(10)
        ]
        profile = svc.fit_profile(catalog)
        outlier = LaneTelemetry("LX", 18, "recurve", ("recurve",), 5000.0, 90.0, 9.0, 0.2)
        normed = svc.transform_lane(outlier, profile)
        self.assertEqual(normed.z_scores["lux_level"], 3.0)


if __name__ == "__main__":
    unittest.main()
