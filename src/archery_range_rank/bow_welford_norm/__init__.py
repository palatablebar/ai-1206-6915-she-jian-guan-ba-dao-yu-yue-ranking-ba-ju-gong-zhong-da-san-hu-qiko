"""Single-pass Welford normalization for archery lane telemetry features."""

from .contracts import (
    FEATURE_KEYS,
    LaneTelemetry,
    NormalizedLaneFeatures,
    WelfordChannelStats,
    WelfordFeatureProfile,
)
from .service import BowWelfordNormService, WelfordOnlineAccumulator

__all__ = [
    "FEATURE_KEYS",
    "LaneTelemetry",
    "NormalizedLaneFeatures",
    "WelfordChannelStats",
    "WelfordFeatureProfile",
    "WelfordOnlineAccumulator",
    "BowWelfordNormService",
]
