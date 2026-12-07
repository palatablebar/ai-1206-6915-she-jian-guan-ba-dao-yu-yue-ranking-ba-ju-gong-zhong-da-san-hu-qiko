"""Distance and bow sliding-window diversification with Decimal largest-remainder quota allocation."""

from .contracts import (
    DiversificationConfig,
    DiversifiedLaneSlot,
    DiversifiedRankingResult,
    QuotaAllocationReport,
    QuotaEntry,
)
from .service import DistanceDivMixService, allocate_distance_quotas

__all__ = [
    "DiversificationConfig",
    "DiversifiedLaneSlot",
    "DiversifiedRankingResult",
    "QuotaAllocationReport",
    "QuotaEntry",
    "DistanceDivMixService",
    "allocate_distance_quotas",
]
