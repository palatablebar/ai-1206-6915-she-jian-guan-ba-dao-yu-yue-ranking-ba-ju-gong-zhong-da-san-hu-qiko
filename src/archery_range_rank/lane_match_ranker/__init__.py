"""Numerically stable lane match ranking, calibration, OOD rejection, and batch-invariant inference."""

from .contracts import (
    BatchLaneSlot,
    LaneMatchRequestResult,
    LaneScoreRecord,
    RankerConfig,
)
from .service import (
    LaneMatchRankerService,
    compute_expected_calibration_error,
    decimal_logsumexp_reference,
    helmholtz_free_energy,
    stable_logsumexp,
    stable_softmax,
)

__all__ = [
    "BatchLaneSlot",
    "LaneMatchRequestResult",
    "LaneScoreRecord",
    "RankerConfig",
    "LaneMatchRankerService",
    "compute_expected_calibration_error",
    "decimal_logsumexp_reference",
    "helmholtz_free_energy",
    "stable_logsumexp",
    "stable_softmax",
]
