"""Evaluation tier summarization helpers matching Table 6 of arXiv:2601.16219."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

ALLOWED_TIERS = frozenset({"regulation", "general", "challenging"})


@dataclass(frozen=True)
class EvalRecord:
    """Single evaluation result item across paper difficulty tiers."""

    tier: str
    passed: bool
    is_adversarial: bool = False


def summarize_tiers(records: Iterable[EvalRecord]) -> dict[str, object]:
    """Compute per-tier pass counts/rates, overall accuracy, and adversarial rejection rate."""
    tier_totals: dict[str, int] = {tier: 0 for tier in ALLOWED_TIERS}
    tier_passed: dict[str, int] = {tier: 0 for tier in ALLOWED_TIERS}
    total = 0
    passed = 0
    adv_total = 0
    adv_passed = 0

    for rec in records:
        if rec.tier not in ALLOWED_TIERS:
            raise ValueError(
                f"Unknown tier {rec.tier!r}; expected one of {sorted(ALLOWED_TIERS)}"
            )
        total += 1
        tier_totals[rec.tier] += 1
        if rec.passed:
            passed += 1
            tier_passed[rec.tier] += 1
        if rec.is_adversarial:
            adv_total += 1
            if rec.passed:
                adv_passed += 1

    if total == 0:
        raise ValueError("Evaluation record list must not be empty")

    tiers = {
        tier: {
            "total": tier_totals[tier],
            "passed": tier_passed[tier],
            "accuracy": (
                round(tier_passed[tier] / tier_totals[tier], 4)
                if tier_totals[tier] > 0
                else None
            ),
        }
        for tier in ("regulation", "general", "challenging")
    }

    return {
        "total": total,
        "passed": passed,
        "overall_accuracy": round(passed / total, 4),
        "adversarial_total": adv_total,
        "adversarial_rejection_rate": (
            round(adv_passed / adv_total, 4) if adv_total > 0 else None
        ),
        "tiers": tiers,
    }
