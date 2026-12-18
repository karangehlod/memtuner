from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from benchmark.judge.calibration import (
    SCORE_BANDS,
    CalibrationCase,
    evaluate_calibration,
    load_calibration_cases,
)


def test_semantically_equivalent_answer_below_four_fails_calibration() -> None:
    cases = (
        CalibrationCase(
            case_id="paraphrase-earth",
            category="paraphrase",
            question="Which planet does the speaker like most?",
            expected_answer="Earth is the speaker's favorite planet.",
            generated_answer="They like Earth the most.",
        ),
    )

    report = evaluate_calibration(cases, {"paraphrase-earth": 1})

    assert not report.passed
    assert report.failed_case_ids == ("paraphrase-earth",)


def test_category_score_bands_match_approved_rubric() -> None:
    assert SCORE_BANDS == {
        "exact": (4, 5),
        "paraphrase": (4, 5),
        "partial": (2, 3),
        "wrong": (1, 2),
    }


def test_calibration_passes_when_every_case_is_in_its_category_band() -> None:
    cases = (
        CalibrationCase("exact", "exact", "Q?", "A", "A"),
        CalibrationCase("paraphrase", "paraphrase", "Q?", "A", "Same meaning"),
        CalibrationCase("partial", "partial", "Q?", "A and B", "A"),
        CalibrationCase("wrong", "wrong", "Q?", "A", "Z"),
    )

    report = evaluate_calibration(cases, {
        "exact": 5,
        "paraphrase": 4,
        "partial": 2,
        "wrong": 1,
    })

    assert report.passed
    assert report.failed_case_ids == ()
    assert report.scores_by_category == {
        "exact": (5,),
        "paraphrase": (4,),
        "partial": (2,),
        "wrong": (1,),
    }


def test_calibration_requires_one_valid_score_per_case() -> None:
    cases = (
        CalibrationCase(
            case_id="wrong-answer",
            category="wrong",
            question="What color is the flag?",
            expected_answer="Blue.",
            generated_answer="Green.",
        ),
    )

    with pytest.raises(ValueError, match="score IDs must match case IDs"):
        evaluate_calibration(cases, {})

    with pytest.raises(ValueError, match="score must be an integer from 1 to 5"):
        evaluate_calibration(cases, {"wrong-answer": 6})

    with pytest.raises(ValueError, match="score must be an integer from 1 to 5"):
        evaluate_calibration(cases, {"wrong-answer": True})


def test_fixture_loader_rejects_unknown_categories(tmp_path) -> None:
    fixture = tmp_path / "cases.json"
    fixture.write_text(json.dumps([{
        "case_id": "unsupported",
        "category": "ambiguous",
        "question": "Q?",
        "expected_answer": "A",
        "generated_answer": "A",
    }]), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown category"):
        load_calibration_cases(fixture)


def test_synthetic_fixture_covers_each_category_five_times() -> None:
    cases = load_calibration_cases(
        Path(__file__).resolve().parents[1] / "fixtures" / "judge_calibration.json"
    )

    assert Counter(case.category for case in cases) == {
        "exact": 5,
        "paraphrase": 5,
        "partial": 5,
        "wrong": 5,
    }
