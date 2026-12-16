"""Backup parking zone evaluation and transparent recommendation ranking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .arrival import ArrivalProbabilityResult
from .config import (
    BACKUP_PROBABILITY_THRESHOLD,
    DEFAULT_PREFERENCE,
    RANKING_WEIGHTS,
    VALID_PREFERENCES,
)
from .travel_time import TravelTimeResult


@dataclass(frozen=True)
class ZoneEvaluation:
    """Combined forecast, travel-time, price, and arrival probability for one zone."""

    facility_id: str
    facility_name: str
    zone_id: str
    zone_type: str
    price_per_hour: float | None
    travel_time: TravelTimeResult
    arrival: ArrivalProbabilityResult


@dataclass(frozen=True)
class RankedRecommendation:
    """A scored candidate zone with transparent component breakdowns."""

    rank: int
    evaluation: ZoneEvaluation
    meets_threshold: bool
    probability_score: float
    travel_time_score: float
    price_score: float
    composite_score: float
    reason: str


@dataclass(frozen=True)
class RecommendationResponse:
    """Primary zone status, backup trigger flag, ranked alternatives, and warnings."""

    primary_zone: ZoneEvaluation | None
    backup_triggered: bool
    threshold: float
    all_low_probability: bool
    warning: str | None
    recommendations: tuple[RankedRecommendation, ...]
    skipped_zones: tuple[tuple[str, str], ...] = ()
    preference: str = DEFAULT_PREFERENCE


def _is_valid_non_negative(value: float | int | None) -> bool:
    """Return True only if value is a finite non-negative number (not bool/NaN/None)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric) and numeric >= 0.0


def normalize_preference(preference: str | None) -> str:
    """Normalize and validate driver preference, defaulting to 'balanced'."""
    if preference is None:
        return DEFAULT_PREFERENCE
    normalized = str(preference).strip().lower()
    if not normalized:
        return DEFAULT_PREFERENCE
    if normalized not in VALID_PREFERENCES:
        raise ValueError(
            f"Unsupported preference '{preference}'. Choose from {VALID_PREFERENCES}."
        )
    return normalized


def _min_max_inverse_score(value: float | None, min_val: float | None, max_val: float | None) -> float:
    """Normalize lower-is-better metric (travel time or price) into [0.0, 1.0].

    Missing or invalid values receive 0.0 rather than a misleading optimistic score.
    """
    if not _is_valid_non_negative(value) or min_val is None or max_val is None:
        return 0.0
    span = max_val - min_val
    if span <= 1e-9:
        return 1.0
    return min(1.0, max(0.0, 1.0 - (float(value) - min_val) / span))


def rank_backup_zones(
    evaluations: Sequence[ZoneEvaluation],
    *,
    primary_zone_id: str | None = None,
    threshold: float = BACKUP_PROBABILITY_THRESHOLD,
    weights: Mapping[str, float] = RANKING_WEIGHTS,
    preference: str | None = None,
    skipped_zones: Sequence[tuple[str, str]] = (),
    top_k: int | None = None,
) -> RecommendationResponse:
    """Evaluate primary zone and rank eligible backup alternatives transparently.

    Preferences:
    - ``None`` / ``"balanced"`` (default): Places ``>= threshold`` alternatives
      ahead of below-threshold alternatives, ranked by weighted composite score
      (``0.60`` probability + ``0.25`` travel time + ``0.15`` price).
    - ``"closest"``: Ranks zones with the shortest valid estimated travel time first.
    - ``"cheapest"``: Ranks zones with the lowest valid parking price first.
    - ``"highest_availability"``: Ranks zones with the highest arrival probability first.

    In all modes:
    - ``primary_zone_id`` is excluded from its own backup list.
    - ``backup_triggered`` uses ``threshold`` (default 0.70).
    - Missing/invalid prices or ETAs are never silently turned into ``0.0`` and are
      ordered behind valid entries when ranking by price or ETA.
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    resolved_pref = normalize_preference(preference)

    weight_sum = sum(weights.values())
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"Ranking weights must sum to 1.0, got {weight_sum:.4f}")

    eval_by_id = {ev.zone_id: ev for ev in evaluations}
    primary_eval = eval_by_id.get(primary_zone_id) if primary_zone_id is not None else None

    if primary_zone_id is not None:
        if primary_eval is None:
            backup_triggered = True
        else:
            backup_triggered = primary_eval.arrival.arrival_probability < threshold
        candidates = [ev for ev in evaluations if ev.zone_id != primary_zone_id]
    else:
        candidates = list(evaluations)
        backup_triggered = any(ev.arrival.arrival_probability < threshold for ev in candidates)

    if not candidates:
        warning = (
            "No eligible backup zones are available to evaluate."
            if primary_zone_id is not None
            else "No eligible parking zones are available to evaluate."
        )
        all_low = primary_eval is None or primary_eval.arrival.arrival_probability < threshold
        return RecommendationResponse(
            primary_zone=primary_eval,
            backup_triggered=backup_triggered,
            threshold=threshold,
            all_low_probability=all_low,
            warning=warning,
            recommendations=(),
            skipped_zones=tuple(skipped_zones),
            preference=resolved_pref,
        )

    valid_etas = [
        float(ev.travel_time.eta_minutes)
        for ev in candidates
        if _is_valid_non_negative(ev.travel_time.eta_minutes)
    ]
    valid_prices = [
        float(ev.price_per_hour)
        for ev in candidates
        if _is_valid_non_negative(ev.price_per_hour)
    ]
    min_eta = min(valid_etas) if valid_etas else None
    max_eta = max(valid_etas) if valid_etas else None
    min_price = min(valid_prices) if valid_prices else None
    max_price = max(valid_prices) if valid_prices else None

    scored_rows: list[tuple[tuple, ZoneEvaluation, float, float, float, float]] = []
    for ev in candidates:
        prob_score = ev.arrival.arrival_probability
        has_eta = _is_valid_non_negative(ev.travel_time.eta_minutes)
        has_price = _is_valid_non_negative(ev.price_per_hour)

        eta_val = float(ev.travel_time.eta_minutes) if has_eta else float("inf")
        price_val = float(ev.price_per_hour) if has_price else float("inf")

        time_score = _min_max_inverse_score(
            ev.travel_time.eta_minutes if has_eta else None, min_eta, max_eta
        )
        price_score = _min_max_inverse_score(
            ev.price_per_hour if has_price else None, min_price, max_price
        )
        meets = prob_score >= threshold

        if resolved_pref == "balanced":
            composite = (
                weights["probability"] * prob_score
                + weights["travel_time"] * time_score
                + weights["price"] * price_score
            )
            sort_key = (
                0 if meets else 1,
                -round(composite, 6),
                -round(prob_score, 6),
                round(eta_val, 6) if has_eta else float("inf"),
                round(price_val, 6) if has_price else float("inf"),
                ev.zone_id,
            )
        elif resolved_pref == "closest":
            composite = time_score
            sort_key = (
                0 if has_eta else 1,
                round(eta_val, 6) if has_eta else float("inf"),
                -round(prob_score, 6),
                0 if has_price else 1,
                round(price_val, 6) if has_price else float("inf"),
                ev.zone_id,
            )
        elif resolved_pref == "cheapest":
            composite = price_score
            sort_key = (
                0 if has_price else 1,
                round(price_val, 6) if has_price else float("inf"),
                -round(prob_score, 6),
                0 if has_eta else 1,
                round(eta_val, 6) if has_eta else float("inf"),
                ev.zone_id,
            )
        else:  # "highest_availability"
            composite = prob_score
            sort_key = (
                -round(prob_score, 6),
                0 if has_eta else 1,
                round(eta_val, 6) if has_eta else float("inf"),
                0 if has_price else 1,
                round(price_val, 6) if has_price else float("inf"),
                ev.zone_id,
            )

        scored_rows.append((sort_key, ev, prob_score, time_score, price_score, composite))

    scored_rows.sort(key=lambda item: item[0])
    if top_k is not None:
        scored_rows = scored_rows[:top_k]

    ranked: list[RankedRecommendation] = []
    for idx, (_, ev, prob_s, time_s, price_s, comp_s) in enumerate(scored_rows, start=1):
        meets = prob_s >= threshold
        status_label = (
            f"meets >={threshold:.0%} threshold"
            if meets
            else f"below {threshold:.0%} threshold"
        )
        eta_str = (
            f"{ev.travel_time.eta_minutes:.1f}m ({ev.travel_time.source})"
            if _is_valid_non_negative(ev.travel_time.eta_minutes)
            else "unavailable"
        )
        price_str = (
            f"{ev.price_per_hour:.0f}/hr"
            if _is_valid_non_negative(ev.price_per_hour)
            else "unavailable"
        )
        reason = (
            f"[{resolved_pref}] {status_label}; arrival P={prob_s:.1%} "
            f"(~{ev.arrival.predicted_free:.1f} free/{ev.arrival.capacity}), "
            f"ETA={eta_str}, price={price_str}"
        )
        ranked.append(
            RankedRecommendation(
                rank=idx,
                evaluation=ev,
                meets_threshold=meets,
                probability_score=round(prob_s, 4),
                travel_time_score=round(time_s, 4),
                price_score=round(price_s, 4),
                composite_score=round(comp_s, 4),
                reason=reason,
            )
        )

    any_safe_backup = any(rec.meets_threshold for rec in ranked)
    primary_safe = primary_eval is not None and primary_eval.arrival.arrival_probability >= threshold
    all_low_probability = (not any_safe_backup) and (not primary_safe)

    warning: str | None = None
    if primary_zone_id is not None and primary_eval is None:
        if any_safe_backup:
            warning = (
                f"Primary zone '{primary_zone_id}' had no eligible current occupancy data; "
                "showing ranked backup zones."
            )
        else:
            warning = (
                f"Primary zone '{primary_zone_id}' had no eligible data, and all backup "
                f"alternatives are below the {threshold:.0%} arrival probability threshold."
            )
    elif all_low_probability:
        warning = (
            f"All evaluated zones have arrival probability below {threshold:.0%}; "
            "no high-confidence parking option is currently available."
        )
    elif backup_triggered and not any_safe_backup:
        warning = (
            f"Primary zone '{primary_zone_id}' is below {threshold:.0%} and no backup zone "
            f"meets the {threshold:.0%} arrival probability threshold."
        )

    return RecommendationResponse(
        primary_zone=primary_eval,
        backup_triggered=backup_triggered,
        threshold=threshold,
        all_low_probability=all_low_probability,
        warning=warning,
        recommendations=tuple(ranked),
        skipped_zones=tuple(skipped_zones),
        preference=resolved_pref,
    )

