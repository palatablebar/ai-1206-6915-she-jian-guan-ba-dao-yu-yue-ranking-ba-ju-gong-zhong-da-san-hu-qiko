"""Archer preference preparation, bow/distance normalization, and fallback defaults."""

from .contracts import (
    DEFAULT_DISTANCE_BY_BOW,
    SUPPORTED_BOW_TYPES,
    SUPPORTED_DISTANCES_M,
    ArcherPrefDiagnostic,
    RawArcherRequest,
    SanitizedArcherRequest,
)
from .service import ArcherPrefPrepService

__all__ = [
    "DEFAULT_DISTANCE_BY_BOW",
    "SUPPORTED_BOW_TYPES",
    "SUPPORTED_DISTANCES_M",
    "ArcherPrefDiagnostic",
    "RawArcherRequest",
    "SanitizedArcherRequest",
    "ArcherPrefPrepService",
]
