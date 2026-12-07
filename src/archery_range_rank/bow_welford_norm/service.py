"""Single-pass Welford online accumulator and robust lane telemetry normalizer."""

from __future__ import annotations

import math
from typing import Iterable

from .contracts import (
    FEATURE_KEYS,
    LaneTelemetry,
    NormalizedLaneFeatures,
    WelfordChannelStats,
    WelfordFeatureProfile,
)


class WelfordOnlineAccumulator:
    """Numerically stable single-pass Welford mean and variance tracker."""

    def __init__(self, feature_name: str, eps: float = 1e-8) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be strictly positive")
        self.feature_name = feature_name
        self.eps = eps
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        """Incorporate one finite observation using Welford recurrence."""
        if not math.isfinite(value):
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def merge(self, other: "WelfordOnlineAccumulator") -> "WelfordOnlineAccumulator":
        """Combine two independent accumulators via Chan's parallel formula."""
        if self.feature_name != other.feature_name:
            raise ValueError("Cannot merge accumulators for different features")
        merged = WelfordOnlineAccumulator(self.feature_name, eps=min(self.eps, other.eps))
        if self.count == 0:
            merged.count = other.count
            merged.mean = other.mean
            merged.m2 = other.m2
            return merged
        if other.count == 0:
            merged.count = self.count
            merged.mean = self.mean
            merged.m2 = self.m2
            return merged
        total = self.count + other.count
        delta = other.mean - self.mean
        merged.count = total
        merged.mean = self.mean + delta * (other.count / total)
        merged.m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        return merged

    def snapshot(self, ddof: int = 0) -> WelfordChannelStats:
        """Compute non-negative variance and stabilized standard deviation."""
        if self.count == 0:
            return WelfordChannelStats(
                feature_name=self.feature_name,
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                stddev=math.sqrt(self.eps),
                is_zero_variance=True,
            )
        denom = max(1, self.count - ddof)
        variance = max(0.0, self.m2 / denom)
        is_zero_var = variance <= 1e-18 or self.count < 2
        stddev = math.sqrt(variance + self.eps)
        return WelfordChannelStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=max(0.0, self.m2),
            variance=variance,
            stddev=stddev,
            is_zero_variance=is_zero_var,
        )


class BowWelfordNormService:
    """Fits frozen Welford feature profiles and standardizes lane telemetry without zero-div."""

    DEFAULT_QUALITY_WEIGHTS: dict[str, float] = {
        "lux_level": 0.28,
        "wind_baffle_score": 0.30,
        "avg_ring_score": 0.32,
        "target_butt_wear": -0.22,
    }

    def __init__(self, eps: float = 1e-8, z_clip: float = 6.0) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        self.eps = eps
        self.z_clip = z_clip

    def fit_profile(self, lanes: Iterable[LaneTelemetry], ddof: int = 0) -> WelfordFeatureProfile:
        """Build a frozen Welford feature profile over a catalog of lanes."""
        accumulators = {key: WelfordOnlineAccumulator(key, eps=self.eps) for key in FEATURE_KEYS}
        diagnostics: list[str] = []
        lane_count = 0

        for lane in lanes:
            lane_count += 1
            vec = lane.feature_vector()
            for key in FEATURE_KEYS:
                val = vec[key]
                if not math.isfinite(val):
                    diagnostics.append(f"NON_FINITE_TELEMETRY_REPLACED:{lane.lane_id}:{key}")
                    continue
                accumulators[key].update(val)

        if lane_count == 0:
            diagnostics.append("EMPTY_LANE_CATALOG")

        channels: dict[str, WelfordChannelStats] = {}
        for key, acc in accumulators.items():
            stats = acc.snapshot(ddof=ddof)
            channels[key] = stats
            if stats.is_zero_variance:
                diagnostics.append(f"ZERO_VARIANCE_FEATURE:{key}")

        return WelfordFeatureProfile(
            channels=channels,
            eps=self.eps,
            diagnostics=tuple(sorted(set(diagnostics))),
        )

    def transform_lane(
        self,
        lane: LaneTelemetry,
        profile: WelfordFeatureProfile,
    ) -> NormalizedLaneFeatures:
        """Normalize one lane independently against a frozen Welford profile."""
        vec = lane.feature_vector()
        z_scores: dict[str, float] = {}
        diags: list[str] = []

        for key in FEATURE_KEYS:
            stats = profile.channels[key]
            raw_val = vec[key]
            if not math.isfinite(raw_val):
                z_scores[key] = 0.0
                diags.append(f"NON_FINITE_TELEMETRY_REPLACED:{key}")
                continue
            if stats.is_zero_variance or stats.count == 0:
                z_scores[key] = 0.0
                diags.append(f"ZERO_VARIANCE_FEATURE:{key}")
                continue
            raw_z = (raw_val - stats.mean) / math.sqrt(stats.variance + profile.eps)
            clipped_z = max(-self.z_clip, min(self.z_clip, raw_z))
            z_scores[key] = clipped_z

        composite = sum(self.DEFAULT_QUALITY_WEIGHTS[k] * z_scores[k] for k in FEATURE_KEYS)
        return NormalizedLaneFeatures(
            lane_id=lane.lane_id,
            distance_m=lane.distance_m,
            primary_bow=lane.primary_bow,
            allowed_bows=lane.allowed_bows,
            z_scores=z_scores,
            composite_quality=composite,
            diagnostics=tuple(sorted(set(diags))),
        )

    def fit_transform(
        self,
        lanes: list[LaneTelemetry],
        ddof: int = 0,
    ) -> tuple[WelfordFeatureProfile, list[NormalizedLaneFeatures]]:
        """Fit profile on lane catalog and normalize each lane deterministically."""
        profile = self.fit_profile(lanes, ddof=ddof)
        normalized = [self.transform_lane(lane, profile) for lane in lanes]
        return profile, normalized
