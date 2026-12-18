"""Strict scoring rules and fixture loading for local judge calibration."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCORE_BANDS: dict[str, tuple[int, int]] = {
    "exact": (4, 5),
    "paraphrase": (4, 5),
    "partial": (2, 3),
    "wrong": (1, 2),
}

_CASE_FIELDS = frozenset({
    "case_id",
    "category",
    "question",
    "expected_answer",
    "generated_answer",
})


@dataclass(frozen=True)
class CalibrationCase:
    case_id: str
    category: str
    question: str
    expected_answer: str
    generated_answer: str


@dataclass(frozen=True)
class CalibrationReport:
    passed: bool
    failed_case_ids: tuple[str, ...]
    scores_by_category: dict[str, tuple[int, ...]]


def load_calibration_cases(path: Path) -> tuple[CalibrationCase, ...]:
    """Load and validate the synthetic held-out cases from JSON."""
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("calibration fixture must contain a non-empty JSON array")

    cases: list[CalibrationCase] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict) or frozenset(item) != _CASE_FIELDS:
            raise ValueError(f"calibration case {index} must have exactly the required fields")
        if any(not isinstance(value, str) or not value.strip() for value in item.values()):
            raise ValueError(f"calibration case {index} fields must be non-empty strings")
        category = item["category"]
        if category not in SCORE_BANDS:
            raise ValueError(f"calibration case {index} has unknown category {category!r}")
        cases.append(CalibrationCase(**item))

    case_ids = [case.case_id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("calibration case IDs must be unique")
    missing_categories = set(SCORE_BANDS) - {case.category for case in cases}
    if missing_categories:
        missing = ", ".join(sorted(missing_categories))
        raise ValueError(f"calibration fixture is missing categories: {missing}")
    return tuple(cases)


def evaluate_calibration(
    cases: tuple[CalibrationCase, ...],
    scores: Mapping[str, int],
) -> CalibrationReport:
    """Apply the agreed category bands and strict all-cases pass criterion."""
    case_ids = [case.case_id for case in cases]
    if not cases or len(set(case_ids)) != len(case_ids):
        raise ValueError("calibration cases must be non-empty with unique IDs")
    if set(scores) != set(case_ids):
        raise ValueError("score IDs must match case IDs")

    category_scores: dict[str, list[int]] = {category: [] for category in SCORE_BANDS}
    failed_case_ids: list[str] = []
    for case in cases:
        band = SCORE_BANDS.get(case.category)
        if band is None:
            raise ValueError(f"unknown calibration category: {case.category!r}")
        score = scores[case.case_id]
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
            raise ValueError("score must be an integer from 1 to 5")
        category_scores[case.category].append(score)
        if not band[0] <= score <= band[1]:
            failed_case_ids.append(case.case_id)

    return CalibrationReport(
        passed=not failed_case_ids,
        failed_case_ids=tuple(failed_case_ids),
        scores_by_category={
            category: tuple(category_scores[category]) for category in SCORE_BANDS
        },
    )
