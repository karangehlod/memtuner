"""Regression tests for temporal applicability and multi-seed study protocol."""

from __future__ import annotations

import pytest

from benchmark.evaluation.base import EvaluationResult
from benchmark.models.run_result import ScenarioMetrics
from benchmark.orchestrator.benchmark_runner import BenchmarkRunner
from benchmark.orchestrator.scenario_runner import ScenarioRunner
from benchmark.workload.scheduler import MatrixRunResult
from benchmark.workload.study_aggregator import StudyAggregator
from benchmark.workload.study_scheduler import StudyRunResult


def _study_result(
    cell_id: str,
    strategy: str,
    seed: int,
    score: float,
) -> StudyRunResult:
    return StudyRunResult(
        cell_id=cell_id,
        run_id=f"run-{cell_id}",
        memory_type="episodic",
        retrieval_strategy=strategy,
        decay_policy="none",
        lambda_value=0.0,
        pruning_threshold=0.15,
        workload_profile="medium_qpd",
        seed=seed,
        recall_at_k=score,
        precision_at_k=score,
        mrr=score,
        temporal_accuracy=0.0,
        success=True,
        study_phase="phase1_baselines",
    )


@pytest.mark.unit
def test_evaluated_temporal_zero_keeps_its_composite_weight() -> None:
    result = MatrixRunResult(
        cell_id="temporal-zero",
        run_id="run-1",
        memory_type="episodic",
        retrieval_strategy="bm25",
        decay_policy="none",
        lambda_value=0.0,
        pruning_threshold=0.15,
        workload_profile="medium_qpd",
        seed=42,
        recall_at_k=1.0,
        precision_at_k=1.0,
        mrr=1.0,
        temporal_accuracy=0.0,
    )
    result.temporal_query_count = 1

    weights = MatrixRunResult.COMPOSITE_WEIGHTS
    expected = sum(weights[key] for key in ("recall", "precision", "mrr")) / sum(weights.values())

    assert result.composite_score() == pytest.approx(expected)


@pytest.mark.unit
def test_report_composite_uses_temporal_applicability_not_score() -> None:
    from scripts.generate_reports import composite
    from scripts.plot_benchmark import _composite

    assert composite(1.0, 1.0, 1.0, 0.0, temporal_query_count=1) == pytest.approx(0.85)
    assert composite(1.0, 1.0, 1.0, 0.0, temporal_query_count=0) == pytest.approx(1.0)
    assert composite(1.0, 1.0, 1.0, 0.0) == pytest.approx(1.0)

    row = {
        "recall_at_k": 1.0,
        "precision_at_k": 1.0,
        "mrr": 1.0,
        "temporal_accuracy": 0.0,
        "temporal_query_count": 1,
    }
    assert _composite(row) == pytest.approx(0.85)


@pytest.mark.unit
def test_scenario_metrics_preserve_count_of_evaluated_temporal_queries() -> None:
    runner = object.__new__(ScenarioRunner)
    metrics = runner._build_scenario_metrics(
        scenario_name="temporal",
        evaluations=[
            EvaluationResult(
                metric_name="benchmark.temporal_accuracy",
                value=0.0,
                query_count=1,
                details={},
            ),
            EvaluationResult(
                metric_name="benchmark.temporal_accuracy",
                value=1.0,
                query_count=0,
                details={"note": "not applicable"},
            ),
        ],
        total_queries=2,
        correct_recalls=1,
    )

    assert metrics.temporal_accuracy == 0.0
    assert getattr(metrics, "temporal_query_count", None) == 1


@pytest.mark.unit
def test_benchmark_aggregate_uses_only_temporal_applicable_queries() -> None:
    runner = object.__new__(BenchmarkRunner)
    scenario_results = [
        ScenarioMetrics(
            scenario_name="applicable",
            recall_at_k=0.5,
            contamination_rate=0.0,
            temporal_accuracy=0.5,
            temporal_query_count=2,
            total_queries=2,
            correct_recalls=1,
        ),
        ScenarioMetrics(
            scenario_name="not-applicable",
            recall_at_k=0.5,
            contamination_rate=0.0,
            temporal_accuracy=1.0,
            temporal_query_count=0,
            total_queries=8,
            correct_recalls=4,
        ),
    ]

    aggregate = runner._compute_aggregates(scenario_results)

    assert aggregate["aggregate_temporal_accuracy"] == pytest.approx(0.5)
    assert aggregate["aggregate_temporal_query_count"] == 2


@pytest.mark.unit
def test_validation_winner_uses_mean_score_per_configuration() -> None:
    results = [
        _study_result("high-variance-42", "bm25", 42, 0.99),
        _study_result("high-variance-123", "bm25", 123, 0.10),
        _study_result("steady-42", "hybrid", 42, 0.60),
        _study_result("steady-123", "hybrid", 123, 0.60),
    ]

    winner = StudyAggregator(results).best_overall()

    assert winner is not None
    assert winner.retrieval_strategy == "hybrid"


@pytest.mark.unit
def test_study_grid_round_trip_preserves_temporal_applicability() -> None:
    result = _study_result("temporal-roundtrip", "hybrid", 42, 0.6)
    result.temporal_query_count = 3

    row = StudyAggregator([result]).build_grid_table()[0]
    restored = StudyRunResult.from_csv_row(row)

    assert row["temporal_query_count"] == 3
    assert restored.temporal_query_count == 3


@pytest.mark.unit
def test_final_test_cells_cover_all_requested_seeds() -> None:
    import benchmark.workload.study_matrix as study_matrix

    build_cells = getattr(study_matrix, "build_final_test_cells", None)
    assert callable(build_cells), "final-test cell builder must support all configured seeds"

    selected = _study_result("winner", "hybrid", 42, 0.6)
    cells = build_cells(
        selected,
        seeds=[42, 123, 456],
        holdout_fraction=0.2,
        ollama_base_url="",
    )

    assert [cell.seed for cell in cells] == [42, 123, 456]
    assert all(cell.retrieval_strategy == "hybrid" for cell in cells)
    assert all(cell.study_phase == "final_test" for cell in cells)


@pytest.mark.unit
def test_final_test_aggregation_reports_partial_failure_and_means_successes() -> None:
    import benchmark.workload.study_aggregator as study_aggregator

    aggregate = getattr(study_aggregator, "aggregate_final_test_results", None)
    assert callable(aggregate), "final-test aggregation must report per-seed failures"

    successful = [
        _study_result("final-42", "hybrid", 42, 0.4),
        _study_result("final-123", "hybrid", 123, 0.8),
    ]
    failed = _study_result("final-456", "hybrid", 456, 0.0)
    failed.success = False
    failed.error_message = "worker failed"

    summary = aggregate([*successful, failed], configured_seeds=[42, 123, 456])

    assert summary["status"] == "partial"
    assert summary["recall_at_k"] == pytest.approx(0.6)
    assert summary["successful_runs"] == 2
    assert summary["failed_runs"][0]["seed"] == 456


@pytest.mark.unit
def test_study_runner_executes_final_test_cells_for_all_seeds(tmp_path) -> None:
    from scripts.study_runner import _run_final_test_protocol

    selection = StudyAggregator([
        _study_result("validation-42", "hybrid", 42, 0.6),
        _study_result("validation-123", "hybrid", 123, 0.6),
    ]).best_configuration_by_mean()
    assert selection is not None

    class RecordingScheduler:
        cells = []

        def run(self, cells, gold_dataset_path, evaluation_horizon):
            self.cells = cells
            self.gold_dataset_path = gold_dataset_path
            self.evaluation_horizon = evaluation_horizon
            return [
                _study_result("final-42", "hybrid", 42, 0.4),
                _study_result("final-123", "hybrid", 123, 0.8),
            ]

    scheduler = RecordingScheduler()
    metadata = _run_final_test_protocol(
        selection=selection,
        scheduler=scheduler,
        configured_seeds=[42, 123, 456],
        holdout_fraction=0.2,
        gold_dataset_path=str(tmp_path / "dataset.json"),
        evaluation_horizon=12,
        ollama_base_url="",
    )

    assert [cell.seed for cell in scheduler.cells] == [42, 123, 456]
    assert all(cell.retrieval_strategy == "hybrid" for cell in scheduler.cells)
    assert scheduler.gold_dataset_path.endswith("dataset.json")
    assert scheduler.evaluation_horizon == 12
    assert metadata["validation_mean_composite_score"] == pytest.approx(
        selection.mean_composite_score
    )
    assert metadata["status"] == "partial"
    assert metadata["failed_runs"] == [{
        "cell_id": "",
        "seed": 456,
        "error": "Final-test worker returned no result.",
    }]


@pytest.mark.unit
def test_archival_floor_response_curve_displays_none_as_no_floor(capsys) -> None:
    from scripts.study_runner import _response_curve

    points = [(None, 0.8), (0.65, 0.5)]
    _response_curve(
        "Archival floor",
        "archival_floor",
        points,
        per_type={"episodic": points},
    )

    output = capsys.readouterr().out
    assert "archival_floor=none" in output
    assert "episodic" in output
    assert "recall=0.8000" in output
