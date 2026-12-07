"""Shifted LogSumExp scorer, temperature scaling calibrator, Helmholtz OOD gate, and batch-invariant cache."""

from __future__ import annotations

from decimal import Decimal, getcontext
import hashlib
import math
from typing import Iterable, Sequence

from archery_range_rank.archer_pref_prep.contracts import SanitizedArcherRequest
from archery_range_rank.bow_welford_norm.contracts import NormalizedLaneFeatures

from .contracts import (
    BatchLaneSlot,
    LaneMatchRequestResult,
    LaneScoreRecord,
    RankerConfig,
)


def stable_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute T * log(sum(exp(x / T))) using max-shift to prevent overflow/underflow."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if not logits:
        return float("-inf")
    scaled = [float(x) / temperature for x in logits]
    max_val = max(scaled)
    if not math.isfinite(max_val):
        return max_val
    acc = sum(math.exp(v - max_val) for v in scaled)
    return temperature * (max_val + math.log(acc))


def decimal_logsumexp_reference(logits: Sequence[float], temperature: float = 1.0) -> Decimal:
    """High-precision Decimal reference oracle for verifying shifted LogSumExp accuracy."""
    if not logits:
        return Decimal("-Infinity")
    ctx = getcontext()
    prev_prec = ctx.prec
    ctx.prec = 60
    try:
        t_dec = Decimal(str(temperature))
        scaled = [Decimal(str(x)) / t_dec for x in logits]
        m = max(scaled)
        total = sum((v - m).exp() for v in scaled)
        return t_dec * (m + total.ln())
    finally:
        ctx.prec = prev_prec


def stable_softmax(
    logits: Sequence[float],
    mask: Sequence[bool] | None = None,
    temperature: float = 1.0,
) -> list[float]:
    """Compute masked temperature-scaled Softmax with zero leakage from masked positions."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    n = len(logits)
    if n == 0:
        return []
    if mask is not None and len(mask) != n:
        raise ValueError("mask length must match logits length")

    valid_indices = [i for i in range(n) if mask is None or mask[i]]
    if not valid_indices:
        return [0.0] * n

    scaled_valid = [float(logits[i]) / temperature for i in valid_indices]
    max_val = max(scaled_valid)
    exps = [math.exp(val - max_val) for val in scaled_valid]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(valid_indices)
        probs = [0.0] * n
        for idx in valid_indices:
            probs[idx] = uniform
        return probs

    probs = [0.0] * n
    for pos, idx in enumerate(valid_indices):
        probs[idx] = exps[pos] / denom
    return probs


def helmholtz_free_energy(
    logits: Sequence[float],
    mask: Sequence[bool] | None = None,
    temperature: float = 1.0,
) -> float:
    """Compute Helmholtz free energy E(x) = -T * logsumexp(logits_valid / T)."""
    if mask is None:
        valid = [float(x) for x in logits]
    else:
        if len(mask) != len(logits):
            raise ValueError("mask length must match logits length")
        valid = [float(x) for x, keep in zip(logits, mask) if keep]
    if not valid:
        return float("inf")
    return -stable_logsumexp(valid, temperature=temperature)


def compute_expected_calibration_error(
    confidences: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    if len(confidences) != len(labels):
        raise ValueError("confidences and labels must have equal length")
    if not confidences or num_bins <= 0:
        return 0.0
    total = len(confidences)
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        indices = [
            i
            for i, p in enumerate(confidences)
            if (p >= low and p < high) or (b == num_bins - 1 and p == 1.0)
        ]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(1.0 if labels[i] else 0.0 for i in indices) / len(indices)
        ece += (len(indices) / total) * abs(avg_acc - avg_conf)
    return ece


class LaneMatchRankerService:
    """Computes calibrated lane match logits, Helmholtz OOD rejection, and batch-invariant ranks."""

    def __init__(self, config: RankerConfig | None = None) -> None:
        self.config = config or RankerConfig(config_hash="default-v1")
        self._cache: dict[tuple[str, str], LaneMatchRequestResult] = {}
        self.invalidation_count: int = 0
        self.last_invalidation_reason: str = ""

    def invalidate_for_config(self, new_config: RankerConfig | str, reason: str = "policy_update") -> int:
        """Broadcast cache invalidation when active policy config_hash changes."""
        if isinstance(new_config, RankerConfig):
            new_hash = new_config.config_hash
            self.config = new_config
        else:
            new_hash = str(new_config)
            self.config = RankerConfig(
                config_hash=new_hash,
                temperature=self.config.temperature,
                ood_energy_threshold=self.config.ood_energy_threshold,
                max_raw_logit=self.config.max_raw_logit,
                min_evidence_logit=self.config.min_evidence_logit,
                supported_bows=self.config.supported_bows,
            )
        stale_keys = [k for k in self._cache if k[0] != new_hash]
        for key in stale_keys:
            del self._cache[key]
        self.invalidation_count += 1
        self.last_invalidation_reason = reason
        return len(stale_keys)

    def _compute_lane_logit(
        self,
        request: SanitizedArcherRequest,
        lane: NormalizedLaneFeatures,
    ) -> tuple[float, bool, int]:
        """Compute bounded raw match logit from bow, distance, lighting, and telemetry features."""
        bow_compatible = request.is_recognized_bow and (request.bow_type in lane.allowed_bows)
        dist_gap = abs(lane.distance_m - request.target_distance_m)
        dist_term = 2.6 if dist_gap == 0 else max(-3.5, 1.4 - 0.14 * dist_gap)
        bow_term = 2.2 if bow_compatible else -4.5
        if bow_compatible and lane.primary_bow == request.bow_type:
            bow_term += 0.65

        light_z = lane.z_scores.get("lux_level", 0.0)
        light_bonus = 0.0
        if request.lighting_pref == "bright":
            light_bonus = 0.45 * light_z
        elif request.lighting_pref == "glare_free":
            light_bonus = -0.35 * light_z
        else:
            light_bonus = 0.15 * light_z

        draw_term = 0.0
        if request.draw_weight_lbs >= 45.0 and lane.distance_m >= 30:
            draw_term = 0.55
        elif request.draw_weight_lbs <= 25.0 and lane.distance_m <= 18:
            draw_term = 0.40

        raw = bow_term + dist_term + lane.composite_quality + light_bonus + draw_term
        if not request.is_recognized_bow or request.draw_weight_out_of_range:
            raw -= 5.0
        bounded = max(-self.config.max_raw_logit, min(self.config.max_raw_logit, raw))
        return bounded, bow_compatible, dist_gap

    def _request_signature(
        self,
        request: SanitizedArcherRequest,
        slots: Sequence[BatchLaneSlot],
    ) -> str:
        """Build deterministic cache signature excluding padding slots."""
        valid_ids = [
            f"{s.lane_features.lane_id}:{s.raw_logit_override}"
            for s in slots
            if not s.is_padding and s.lane_features is not None
        ]
        raw_sig = (
            f"{request.request_id}|{request.bow_type}|{request.target_distance_m}|"
            f"{request.draw_weight_lbs}|{request.lighting_pref}|{','.join(valid_ids)}"
        )
        return hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16]

    def score_slots(
        self,
        request: SanitizedArcherRequest,
        slots: Sequence[BatchLaneSlot],
        use_cache: bool = True,
    ) -> LaneMatchRequestResult:
        """Score one request over candidate slots with padding isolation and OOD check."""
        sig = self._request_signature(request, slots)
        cache_key = (self.config.config_hash, sig)
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return LaneMatchRequestResult(
                request_id=cached.request_id,
                config_hash=cached.config_hash,
                free_energy=cached.free_energy,
                is_ood=cached.is_ood,
                rejection_reason=cached.rejection_reason,
                temperature=cached.temperature,
                scores=cached.scores,
                cache_hit=True,
                diagnostics=cached.diagnostics,
            )

        valid_entries: list[tuple[NormalizedLaneFeatures, float, bool, int]] = []
        raw_logits: list[float] = []
        mask: list[bool] = []

        for slot in slots:
            if slot.is_padding or slot.lane_features is None:
                raw_logits.append(0.0)
                mask.append(False)
                continue
            lane = slot.lane_features
            if slot.raw_logit_override is not None:
                logit = max(-self.config.max_raw_logit, min(self.config.max_raw_logit, float(slot.raw_logit_override)))
                bow_ok = request.is_recognized_bow and (request.bow_type in lane.allowed_bows)
                dist_gap = abs(lane.distance_m - request.target_distance_m)
            else:
                logit, bow_ok, dist_gap = self._compute_lane_logit(request, lane)
            valid_entries.append((lane, logit, bow_ok, dist_gap))
            raw_logits.append(logit)
            mask.append(True)

        if not valid_entries:
            empty_result = LaneMatchRequestResult(
                request_id=request.request_id,
                config_hash=self.config.config_hash,
                free_energy=float("inf"),
                is_ood=True,
                rejection_reason="EMPTY_VALID_CANDIDATES",
                temperature=self.config.temperature,
                scores=(),
                cache_hit=False,
                diagnostics=("EMPTY_VALID_CANDIDATES",),
            )
            if use_cache:
                self._cache[cache_key] = empty_result
            return empty_result

        probs_all = stable_softmax(raw_logits, mask=mask, temperature=self.config.temperature)
        valid_probs = [p for p, keep in zip(probs_all, mask) if keep]
        valid_logits = [x for x, keep in zip(raw_logits, mask) if keep]
        energy = helmholtz_free_energy(raw_logits, mask=mask, temperature=self.config.temperature)

        diags: list[str] = []
        is_ood = False
        rejection_reason = ""

        if not request.is_recognized_bow or request.bow_type not in self.config.supported_bows:
            is_ood = True
            rejection_reason = "OOD_UNSUPPORTED_BOW_SPEC"
            diags.append("OOD_UNSUPPORTED_BOW_SPEC")
        elif request.draw_weight_out_of_range:
            is_ood = True
            rejection_reason = "OOD_DRAW_WEIGHT_OUT_OF_RANGE"
            diags.append("OOD_DRAW_WEIGHT_OUT_OF_RANGE")
        elif energy > self.config.ood_energy_threshold:
            is_ood = True
            rejection_reason = "OOD_FREE_ENERGY_EXCEEDED"
            diags.append("OOD_FREE_ENERGY_EXCEEDED")
        elif max(valid_logits) < self.config.min_evidence_logit:
            is_ood = True
            rejection_reason = "OOD_LOW_EVIDENCE_LOGITS"
            diags.append("OOD_LOW_EVIDENCE_LOGITS")

        records = [
            LaneScoreRecord(
                lane_id=lane.lane_id,
                distance_m=lane.distance_m,
                bow_type=lane.primary_bow,
                raw_logit=logit,
                calibrated_prob=prob,
                bow_compatible=bow_ok,
                distance_gap_m=dist_gap,
                composite_quality=lane.composite_quality,
            )
            for (lane, logit, bow_ok, dist_gap), prob in zip(valid_entries, valid_probs)
        ]
        records.sort(key=lambda r: (-r.calibrated_prob, -r.raw_logit, r.lane_id))

        result = LaneMatchRequestResult(
            request_id=request.request_id,
            config_hash=self.config.config_hash,
            free_energy=energy,
            is_ood=is_ood,
            rejection_reason=rejection_reason,
            temperature=self.config.temperature,
            scores=tuple(records),
            cache_hit=False,
            diagnostics=tuple(diags),
        )
        if use_cache:
            self._cache[cache_key] = result
        return result

    def score_single(
        self,
        request: SanitizedArcherRequest,
        lanes: Iterable[NormalizedLaneFeatures],
        use_cache: bool = True,
    ) -> LaneMatchRequestResult:
        """Score a single reservation request over unpadded lane features."""
        slots = [BatchLaneSlot(lane_features=lane, is_padding=False) for lane in lanes]
        return self.score_slots(request, slots, use_cache=use_cache)

    def score_batch(
        self,
        batch_items: Sequence[tuple[SanitizedArcherRequest, Sequence[BatchLaneSlot]]],
        use_cache: bool = True,
    ) -> list[LaneMatchRequestResult]:
        """Score a mixed-length padded batch with strict per-request batch invariance."""
        return [
            self.score_slots(req, slots, use_cache=use_cache)
            for req, slots in batch_items
        ]

    def cache_size(self) -> int:
        """Return number of currently cached request results."""
        return len(self._cache)
