"""Tests for study visualization metadata and chart rendering."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from benchmark.reporting.study_visualizer import StudyVisualizer


@pytest.mark.unit
def test_visualizer_discloses_partial_study_and_evaluation_context(tmp_path) -> None:
    result = SimpleNamespace(
        success=True,
        study_phase="phase1_baselines",
        decay_policy="none",
        lambda_value=0.0,
        retrieval_strategy="bm25",
        test_holdout_fraction=0.2,
    )
    visualizer = StudyVisualizer(
        [result],
        tmp_path,
        run_metadata={"leakage": {"status": "clean"}},
    )

    assert visualizer._evaluation_caption() == "Holdout: 20% | Leakage: clean"
    assert visualizer._missing_full_report_sections() == [
        "embedding",
        "hybrid",
        "reranker",
        "decay",
    ]


@pytest.mark.unit
def test_visualizer_marks_missing_holdout_not_recorded(tmp_path) -> None:
    result = SimpleNamespace(
        success=True,
        study_phase="phase1_baselines",
        decay_policy="none",
        lambda_value=0.0,
        retrieval_strategy="bm25",
        test_holdout_fraction=None,
    )
    visualizer = StudyVisualizer([result], tmp_path)

    assert visualizer._evaluation_caption() == "Holdout: not recorded | Leakage: not checked"


@pytest.mark.unit
def test_visualizer_flags_grid_with_only_partial_holdout_metadata(tmp_path) -> None:
    """A merged legacy grid must not be captioned as a clean 20% holdout run."""
    def _result(holdout):
        return SimpleNamespace(
            success=True,
            study_phase="phase1_baselines",
            decay_policy="none",
            lambda_value=0.0,
            retrieval_strategy="bm25",
            test_holdout_fraction=holdout,
        )

    visualizer = StudyVisualizer(
        [_result(0.2), _result(None)],
        tmp_path,
        run_metadata={"leakage": {"status": "clean"}},
    )

    caption = visualizer._evaluation_caption()

    assert "20%" in caption
    assert "unrecorded" in caption


@pytest.mark.unit
def test_ci_comparison_renders_constant_recall_without_negative_error_bars(tmp_path) -> None:
    from benchmark.reporting.study_visualizer import _require_matplotlib

    result = SimpleNamespace(
        success=True,
        study_phase="phase1_baselines",
        backend="native",
        decay_policy="none",
        recall_at_k=0.1301,
        retrieval_strategy="bm25l",
        total_queries=61,
        correct_recalls=8,
        latency_p50_ms=0.0,
        latency_mean_ms=0.0,
        latency_p99_ms=0.0,
    )
    visualizer = StudyVisualizer([result] * 10, tmp_path)
    plt, _, np = _require_matplotlib()

    try:
        path = visualizer._plot_ci_comparison(plt, np)
        assert (tmp_path / "ci_comparison.png").is_file()
        assert path.endswith("ci_comparison.png")
    finally:
        plt.close("all")
