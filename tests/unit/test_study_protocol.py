"""Regression tests for temporal applicability and multi-seed study protocol."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark.evaluation.base import EvaluationResult
from benchmark.models.run_result import ScenarioMetrics
from benchmark.orchestrator.benchmark_runner import BenchmarkRunner
from benchmark.orchestrator.scenario_runner import ScenarioRunner
from benchmark.workload.matrix import DecaySpec
from benchmark.workload.scheduler import MatrixRunResult
from benchmark.workload.study_aggregator import StudyAggregator
from benchmark.workload.study_matrix import StudyCell
from benchmark.workload.study_scheduler import StudyRunResult, StudyScheduler


@pytest.mark.unit
def test_scenario_metrics_keeps_query_audit_out_of_metric_serialization() -> None:
    audit_records = [{"query_index": 0, "day": 2, "retrieval_latency_ms": 1.25}]
    metrics = ScenarioMetrics(
        scenario_name="audit",
        recall_at_k=0.0,
        contamination_rate=0.0,
        temporal_accuracy=0.0,
        total_queries=1,
        correct_recalls=0,
        query_audit_records=audit_records,
    )

    assert metrics.query_audit_records == audit_records
    assert "query_audit_records" not in metrics.model_dump()


@pytest.mark.unit
def test_query_audit_writer_persists_only_allowlisted_fields(tmp_path: Path) -> None:
    writer = getattr(StudyScheduler, "_write_query_audit", None)
    assert callable(writer)

    path = writer(
        tmp_path,
        "run-1",
        "cell-1",
        [
            {
                "query_index": 0,
                "task_id": "task-1",
                "dataset_day": 3,
                "retrieval_latency_ms": 4.5,
                "judge_method": "llm_judge",
                "judge_score": 0.8,
                "judge_raw_score": 4,
                "judge_raw_response": "4",
                "generated_answer": "A generated response.",
                "query": "private query text",
                "gold_answer": "private expected answer",
                "retrieved_context": "private memory context",
            }
        ],
    )

    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["run_id"] == "run-1"
    assert row["cell_id"] == "cell-1"
    assert row["task_id"] == "task-1"
    assert row["generated_answer"] == "A generated response."
    assert not {"query", "gold_answer", "retrieved_context"} & row.keys()


def _read_audit_rows(directory: Path) -> list[dict[str, object]]:
    """Collect every audit row written under a run output directory."""
    rows: list[dict[str, object]] = []
    for path in sorted(directory.glob("query_audit_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


@pytest.mark.unit
def test_query_audit_keeps_records_from_every_cell_in_a_run(tmp_path: Path) -> None:
    """Each cell's audit evidence must survive — one cell must not clobber another."""
    for cell_id in ("cell-aaa", "cell-bbb", "cell-ccc"):
        StudyScheduler._write_query_audit(
            tmp_path,
            "shared-run",
            cell_id,
            [{"query_index": 0, "task_id": f"task-{cell_id}"}],
        )

    rows = _read_audit_rows(tmp_path)

    assert {str(row["cell_id"]) for row in rows} == {"cell-aaa", "cell-bbb", "cell-ccc"}
    assert len(rows) == 3


@pytest.mark.unit
def test_query_audit_survives_concurrent_cell_writes(tmp_path: Path) -> None:
    """Study cells run in a shared ThreadPoolExecutor, so writes overlap in-process."""
    from concurrent.futures import ThreadPoolExecutor

    records_per_cell = 25
    cell_ids = [f"cell-{index:03d}" for index in range(8)]

    def write_cell(cell_id: str) -> None:
        StudyScheduler._write_query_audit(
            tmp_path,
            "shared-run",
            cell_id,
            [
                {"query_index": index, "task_id": f"task-{index}"}
                for index in range(records_per_cell)
            ],
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write_cell, cell_ids))

    rows = _read_audit_rows(tmp_path)

    assert len(rows) == len(cell_ids) * records_per_cell
    assert {str(row["cell_id"]) for row in rows} == set(cell_ids)


@pytest.mark.unit
@pytest.mark.skipif(os.name != "posix", reason="POSIX file mode bits only")
def test_query_audit_artifact_is_not_world_readable(tmp_path: Path) -> None:
    """Traces carry model text that may quote dataset content — keep them owner-only."""
    path = StudyScheduler._write_query_audit(
        tmp_path,
        "run-1",
        "cell-1",
        [{"query_index": 0, "task_id": "task-1"}],
    )

    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.unit
def test_study_summary_warns_when_only_some_cells_recorded_a_holdout() -> None:
    """Merging a legacy grid must not silently report the recorded fraction alone."""
    recorded = _study_result("recorded", "hybrid", 42, 0.6)
    recorded.test_holdout_fraction = 0.2
    unrecorded = _study_result("unrecorded", "hybrid", 43, 0.6)
    unrecorded.test_holdout_fraction = None

    protocol = StudyAggregator([recorded, unrecorded]).study_summary()["evaluation_protocol"]

    assert protocol["test_holdout_fractions"] == [0.2]
    assert protocol["results_missing_test_holdout_fraction"] == 1
    assert "not recorded for 1 of 2 results" in protocol["warning"]


@pytest.mark.unit
def test_text_report_discloses_partial_holdout_metadata() -> None:
    """The report header must not present a recorded fraction as the whole protocol."""
    from benchmark.workload.study_aggregator import StudyReporter

    recorded = _study_result("recorded", "hybrid", 42, 0.6)
    recorded.test_holdout_fraction = 0.2
    unrecorded = _study_result("unrecorded", "hybrid", 43, 0.6)
    unrecorded.test_holdout_fraction = None

    lines = StudyReporter(Path("."))._format_report(
        StudyAggregator([recorded, unrecorded]), "run-1"
    )
    holdout_line = next(line for line in lines if line.startswith("Holdout:"))

    assert "20%" in holdout_line
    assert "unrecorded" in holdout_line


@pytest.mark.integration
@pytest.mark.parametrize("async_queries", ["false", "true"])
def test_study_scheduler_query_audit_is_opt_in_for_real_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    async_queries: str,
) -> None:
    from benchmark.gold.schema import (
        GoldDataset,
        GoldDayEvents,
        GoldExpectedResult,
        GoldMemoryEvent,
        GoldQuery,
    )

    for variable in (
        "BENCHMARK_JUDGE_MODEL",
        "BENCHMARK_JUDGE_BASE_URL",
        "BENCHMARK_LLM_BASE_URL",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("BENCHMARK_ASYNC_QUERIES", async_queries)

    dataset = GoldDataset(
        scenario="query-audit-e2e",
        description="Synthetic one-query audit verification.",
        events=[
            GoldDayEvents(
                day=0,
                memory_events=[
                    GoldMemoryEvent(
                        id="event-1",
                        user_id="user-1",
                        type="episodic",
                        content="The synthetic test fact is stored in this memory.",
                        importance=0.8,
                        task_id="task-1",
                    )
                ],
            )
        ],
        queries=[
            GoldQuery(
                day=1,
                query="What synthetic test fact was stored?",
                task_id="task-1",
                user_id="user-1",
                expected=GoldExpectedResult(memory_ids=["event-1"]),
                gold_answer="The synthetic test fact.",
            )
        ],
    )
    dataset_path = tmp_path / "synthetic_audit.json"
    dataset_path.write_text(dataset.model_dump_json(), encoding="utf-8")
    cell = StudyCell(
        memory_type="episodic",
        retrieval_strategy="bm25",
        decay=DecaySpec(policy="none", lambda_value=0.0, pruning_threshold=0.15),
        workload_profile="arena",
        embedding_model="",
        embedding_backend="none",
        bm25_weight=1.0,
        test_holdout_fraction=0.0,
        study_phase="audit-test",
    )

    default_dir = tmp_path / "default"
    default_results = StudyScheduler(max_workers=1, output_dir=str(default_dir)).run(
        [cell], str(dataset_path), evaluation_horizon=2
    )
    assert default_results[0].success
    assert not list(default_dir.glob("query_audit_*.jsonl"))

    audited_dir = tmp_path / "audited"
    audited_results = StudyScheduler(max_workers=1, output_dir=str(audited_dir)).run(
        [cell],
        str(dataset_path),
        evaluation_horizon=2,
        query_audit_enabled=True,
    )
    assert audited_results[0].success
    audit_files = list(audited_dir.glob("query_audit_*.jsonl"))
    assert len(audit_files) == 1
    row = json.loads(audit_files[0].read_text(encoding="utf-8").splitlines()[0])
    assert row["cell_id"] == cell.cell_id
    assert row["scenario_name"] == "query-audit-e2e"
    assert row["task_id"] == "task-1"
    assert row["retrieval_latency_ms"] >= 0
    assert "query" not in row
    assert "gold_answer" not in row
    assert "retrieved_context" not in row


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


def _preflight_dataset():
    from benchmark.gold.schema import (
        GoldDataset,
        GoldDayEvents,
        GoldExpectedResult,
        GoldMemoryEvent,
        GoldQuery,
    )

    events = []
    queries = []
    for day in range(40):
        memory_id = f"memory-{day}"
        events.append(
            GoldDayEvents(
                day=day,
                memory_events=[
                    GoldMemoryEvent(
                        id=memory_id,
                        user_id=f"user-{day}",
                        type="episodic",
                        content=f"Memory passage for day {day} with unique facts.",
                        importance=0.5,
                        task_id=f"task-{day}",
                    )
                ],
            )
        )
        queries.append(
            GoldQuery(
                day=day,
                query=f"Question about event day {day}?",
                task_id=f"task-{day}",
                user_id=f"user-{day}",
                expected=GoldExpectedResult(memory_ids=[f"memory-{max(0, day - 8)}"]),
                gold_answer=f"Answer for day {day}" if day not in (8, 9) else None,
            )
        )

    return GoldDataset(
        scenario="preflight-test",
        description="A synthetic dataset for study preflight tests.",
        events=events,
        queries=queries,
    )


def _run_study_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    dataset,
    *,
    allow_small_sample: bool,
    include_grid_csv: bool = False,
):
    import benchmark.evaluation.leakage_checker as leakage_module
    import benchmark.gold.oracle as oracle_module
    import benchmark.workload.study_aggregator as aggregator_module
    import benchmark.workload.study_scheduler as scheduler_module
    import scripts.study_runner as runner_module

    captured = {"leakage": None, "run_metadata": None, "report_written": False}

    class FakeGoldOracle:
        def load_dataset(self, *_args, **_kwargs):
            return dataset

    class FakeLeakageChecker:
        def __init__(self, **_kwargs):
            pass

        def check(self, queries, memories, **ownership):
            captured["leakage"] = (list(queries), dict(memories), ownership)
            return SimpleNamespace(
                is_clean=True,
                leaked_count=0,
                total_queries=len(queries),
                leakage_rate=0.0,
            )

    class FakeAggregator:
        def __init__(self, *_args, **_kwargs):
            pass

        def study_summary(self):
            return {"recommendations": {}}

        def best_configuration_by_mean(self):
            return None

    class FakeReporter:
        def __init__(self, *_args, **_kwargs):
            pass

        def write_all(self, *_args, **kwargs):
            captured["report_written"] = True
            captured["run_metadata"] = kwargs["run_metadata"]
            if include_grid_csv:
                grid_csv = tmp_path / "study_preflight-test_grid.csv"
                grid_csv.write_text(
                    "total_queries,study_phase\n2,phase1_baselines\n",
                    encoding="utf-8",
                )
                captured["grid_csv_path"] = grid_csv
                return {"grid_csv": str(grid_csv)}
            return {}

    class FakeScheduler:
        def __init__(self, **_kwargs):
            pass

    dataset_path = tmp_path / "gold.json"
    dataset_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(oracle_module, "GoldOracle", FakeGoldOracle)
    monkeypatch.setattr(aggregator_module, "StudyAggregator", FakeAggregator)
    monkeypatch.setattr(aggregator_module, "StudyReporter", FakeReporter)
    monkeypatch.setattr(scheduler_module, "StudyScheduler", FakeScheduler)
    monkeypatch.setattr(leakage_module, "LeakageChecker", FakeLeakageChecker)
    monkeypatch.setattr(runner_module, "_detect_memory_types", lambda *_args: ["episodic"])
    monkeypatch.setattr(runner_module, "_print_summary", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner_module, "_write_leaderboards_json", lambda *_args: None)
    monkeypatch.setattr(runner_module, "_trigger_report_generation", lambda *_args: None)
    monkeypatch.setenv("BENCHMARK_JUDGE_MODEL", "qwen-local")
    monkeypatch.setenv("BENCHMARK_JUDGE_BASE_URL", "http://localhost:18180/v1")

    args = SimpleNamespace(
        workload=None,
        evaluation_horizon=10,
        workers=1,
        output_dir=str(tmp_path),
        leakage_policy="warn",
        memory_types=["episodic"],
        _yaml_local_models=[],
        _yaml_api_models=[],
        _yaml_rerankers=["none"],
        _yaml_skip_models=[],
        skip_models=[],
        only_models=[],
        skip_rerankers=[],
        seeds=None,
        seed=42,
        test_holdout_fraction=0.2,
        final_test_holdout_fraction=0.0,
        ollama_url="http://localhost:18180/v1",
        judge_model="qwen-local",
        early_stop_patience=3,
        no_plots=True,
        allow_small_sample=allow_small_sample,
    )
    result = runner_module._run_single_dataset(
        args,
        dataset_path,
        phases=[],
        project_root=str(tmp_path),
        run_id="preflight-test",
        output_dir=tmp_path,
    )
    return result, captured


def _reranker_cache_dataset(query_users: tuple[str, ...]):
    from benchmark.gold.schema import (
        GoldDataset,
        GoldDayEvents,
        GoldExpectedResult,
        GoldMemoryEvent,
        GoldQuery,
    )
    from benchmark.models.memory_event import MemoryType

    memories = [
        GoldMemoryEvent(
            id=f"{user_id}-memory-{index}",
            user_id=user_id,
            type=MemoryType.EPISODIC,
            content=(
                f"orchid clue for {user_id} number {index}"
                if index < 2
                else f"ordinary record for {user_id} number {index}"
            ),
            importance=0.5,
            task_id=f"task-{user_id}-{index}",
        )
        for user_id in ("u1", "u2")
        for index in range(5)
    ]
    queries = [
        GoldQuery(
            day=0,
            query="orchid",
            task_id=f"query-{user_id}",
            user_id=user_id,
            expected=GoldExpectedResult(memory_ids=[f"{user_id}-memory-0"]),
        )
        for user_id in query_users
    ]
    return GoldDataset(
        scenario="reranker-cache-test",
        description="Synthetic data for reranker cache isolation tests.",
        user_ids=["u1", "u2"],
        events=[GoldDayEvents(day=0, memory_events=memories)],
        queries=queries,
    )


def _precompute_reranker_candidates(monkeypatch, dataset) -> None:
    import benchmark.memory.strategies.llm_rerank_strategy as rerank_module
    from benchmark.gold.oracle import GoldOracle
    from scripts.study_runner import _inject_bm25_candidate_cache

    monkeypatch.setattr(rerank_module, "_BM25_CANDIDATE_CACHE", {})
    monkeypatch.setattr(
        GoldOracle,
        "load_dataset",
        lambda _self, *_args, **_kwargs: dataset,
    )
    _inject_bm25_candidate_cache([], "synthetic-gold.json", evaluation_horizon=1)


@pytest.mark.unit
def test_phase5_precompute_error_does_not_print_dataset_content(monkeypatch, capsys):
    from benchmark.gold.oracle import GoldOracle
    from scripts.study_runner import _inject_bm25_candidate_cache

    def raise_dataset_error(*_args, **_kwargs):
        raise ValueError("private memory content")

    monkeypatch.setattr(GoldOracle, "load_dataset", raise_dataset_error)

    _inject_bm25_candidate_cache([], "synthetic-gold.json", evaluation_horizon=1)

    output = capsys.readouterr().out
    assert "ValueError" in output
    assert "private memory content" not in output


@pytest.mark.unit
def test_phase5_candidate_cache_keeps_duplicate_queries_user_scoped(monkeypatch):
    from datetime import datetime

    from benchmark.memory.strategies.llm_rerank_strategy import LLMRerankStrategy
    from benchmark.models.memory_event import MemoryEvent

    dataset = _reranker_cache_dataset(("u1", "u2"))
    _precompute_reranker_candidates(monkeypatch, dataset)
    memories = [
        MemoryEvent(
            id=event.id,
            user_id=event.user_id,
            type=event.type,
            content=event.content,
            timestamp=datetime.now(),
            importance=event.importance,
            task_id=event.task_id,
        )
        for event in dataset.events[0].memory_events
    ]
    strategy = LLMRerankStrategy(
        reranker_strategy="api",
        model_name="test-reranker",
        api_provider_order=["ollama"],
        ollama_base_url="http://127.0.0.1:9",
    )
    strategy.index(memories)
    provider_documents = []
    monkeypatch.setattr(
        strategy,
        "_request_rerank_scores",
        lambda _query, documents: (
            provider_documents.extend(documents) or [1.0] * len(documents)
        ),
    )

    try:
        results = strategy.retrieve("orchid", top_k=10, user_id="u2")
    finally:
        if strategy._client is not None:
            strategy._client.close()

    assert results
    assert all(memory_id.startswith("u2-") for memory_id, _ in results)
    assert provider_documents
    assert all("for u2" in document for document in provider_documents)


@pytest.mark.unit
@pytest.mark.parametrize("clear_before_reindex", [False, True])
def test_phase5_candidate_cache_is_refreshed_after_corpus_changes(
    monkeypatch, clear_before_reindex
):
    from datetime import datetime

    from benchmark.memory.strategies.llm_rerank_strategy import LLMRerankStrategy
    from benchmark.models.memory_event import MemoryEvent, MemoryType

    dataset = _reranker_cache_dataset(("u2",))
    _precompute_reranker_candidates(monkeypatch, dataset)
    memories = [
        MemoryEvent(
            id=event.id,
            user_id=event.user_id,
            type=event.type,
            content=event.content,
            timestamp=datetime.now(),
            importance=event.importance,
            task_id=event.task_id,
        )
        for event in dataset.events[0].memory_events
    ]
    strategy = LLMRerankStrategy()
    strategy.index(memories)
    assert strategy.retrieve("orchid", top_k=10, user_id="u2")

    updated_memories = memories + [
        MemoryEvent(
            id="u2-new-memory",
            user_id="u2",
            type=MemoryType.EPISODIC,
            content="orchid clue for user u2 added after indexing",
            timestamp=datetime.now(),
            importance=0.5,
            task_id="task-u2-new",
        )
    ]
    if clear_before_reindex:
        strategy.clear()
    strategy.index(updated_memories)

    results = strategy.retrieve("orchid", top_k=10, user_id="u2")

    assert "u2-new-memory" in {memory_id for memory_id, _ in results}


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
def test_composer_honors_configured_evaluation_horizon() -> None:
    from benchmark.application.composer import BenchmarkComposer

    config = SimpleNamespace(benchmark=SimpleNamespace(evaluation_horizon=10))
    dataset = SimpleNamespace(
        events=[SimpleNamespace(day=39)],
        queries=[SimpleNamespace(day=39)],
    )

    assert BenchmarkComposer()._compute_effective_horizon(config, dataset) == 10


@pytest.mark.unit
def test_runner_rejects_small_scored_validation_window_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys,
) -> None:
    result, captured = _run_study_preflight(
        monkeypatch,
        tmp_path,
        _preflight_dataset(),
        allow_small_sample=False,
    )

    output = capsys.readouterr()
    assert result is None
    assert not captured["report_written"]
    assert "only 2 scored validation queries" in output.err


@pytest.mark.unit
def test_smoke_override_still_rejects_zero_scored_queries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys,
) -> None:
    dataset = _preflight_dataset().model_copy(update={"queries": []})
    result, captured = _run_study_preflight(
        monkeypatch,
        tmp_path,
        dataset,
        allow_small_sample=True,
    )

    output = capsys.readouterr()
    assert result is None
    assert captured["leakage"] is None
    assert not captured["report_written"]
    assert "no scored queries" in output.err


@pytest.mark.unit
def test_smoke_override_reports_scored_leakage_and_judge_coverage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result, captured = _run_study_preflight(
        monkeypatch,
        tmp_path,
        _preflight_dataset(),
        allow_small_sample=True,
    )

    assert result is None
    assert captured["report_written"]
    assert captured["leakage"] == (
        ["Question about event day 8?", "Question about event day 9?"],
        {
            f"memory-{day}": f"Memory passage for day {day} with unique facts."
            for day in range(8)
        },
        {
            "query_user_ids": ["user-8", "user-9"],
            "memory_user_ids": {f"memory-{day}": f"user-{day}" for day in range(8)},
        },
    )
    metadata = captured["run_metadata"]
    assert metadata["evaluation"]["requested_horizon"] == 10
    assert metadata["evaluation"]["effective_horizon"] == 10
    assert metadata["evaluation"]["scored_query_count"] == 2
    assert metadata["evaluation"]["sample_adequacy"] == "smoke_override"
    assert metadata["leakage"]["total_queries"] == 2
    assert metadata["leakage"]["total_memories"] == 8
    assert metadata["evaluation"]["judge_coverage"] == {
        "configured": True,
        "scored_queries": 2,
        "queries_with_gold_answer": 0,
        "coverage": 0.0,
        "status": "no_gold_answers",
        "observed_judge_query_evaluations": 0,
    }


@pytest.mark.unit
def test_runner_prints_the_renamed_grid_csv_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys,
) -> None:
    result, _ = _run_study_preflight(
        monkeypatch,
        tmp_path,
        _preflight_dataset(),
        allow_small_sample=True,
        include_grid_csv=True,
    )

    output = capsys.readouterr().out
    grid_line = next(
        line for line in output.splitlines() if line.strip().startswith("grid_csv")
    )
    reported_path = Path(grid_line.split(":", 1)[1].strip())

    assert reported_path.is_file()
    assert reported_path != tmp_path / "study_preflight-test_grid.csv"
    assert reported_path == result


@pytest.mark.unit
def test_judge_coverage_counts_answers_only_for_scored_queries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    dataset = _preflight_dataset()
    dataset = dataset.model_copy(
        update={
            "queries": [
                query.model_copy(update={"gold_answer": "Expected answer"})
                if query.day == 8
                else query
                for query in dataset.queries
            ]
        }
    )

    _, captured = _run_study_preflight(
        monkeypatch,
        tmp_path,
        dataset,
        allow_small_sample=True,
    )

    coverage = captured["run_metadata"]["evaluation"]["judge_coverage"]
    assert coverage["scored_queries"] == 2
    assert coverage["queries_with_gold_answer"] == 1
    assert coverage["coverage"] == 0.5
    assert coverage["status"] == "partial_coverage"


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


@pytest.mark.unit
def test_phase3_fast_sweep_uses_selected_api_embedding_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    sample_memory_event,
) -> None:
    import benchmark.memory.strategies.api_embeddings_strategy as api_embeddings
    from benchmark.gold.oracle import GoldOracle
    from scripts.study_runner import _run_phase3_fast_sweep

    dataset = SimpleNamespace(
        events=[SimpleNamespace(day=0, memory_events=[sample_memory_event])],
        metadata={},
        queries=[
            SimpleNamespace(
                day=0,
                query="Which memory is relevant?",
                user_id=sample_memory_event.user_id,
                expected=SimpleNamespace(memory_ids=[sample_memory_event.id]),
            )
        ],
    )
    monkeypatch.setattr(
        GoldOracle,
        "load_dataset",
        lambda self, *_args, **_kwargs: dataset,
    )

    class RecordingApiEmbeddingsStrategy:
        instances = []

        def __init__(self, model_name: str) -> None:
            self.model_name = model_name
            self.memories = []
            self.instances.append(self)

        def index(self, memories) -> None:
            self.memories = memories

        def retrieve(self, query, top_k=5, user_id=None):
            return [
                (memory.id, 1.0)
                for memory in self.memories
                if user_id is None or memory.user_id == user_id
            ][:top_k]

    monkeypatch.setattr(
        api_embeddings,
        "ApiEmbeddingsStrategy",
        RecordingApiEmbeddingsStrategy,
    )

    results = _run_phase3_fast_sweep(
        best_embed="bge-m3",
        gold_path=tmp_path / "dataset.json",
        memory_types=["episodic"],
        weights=[0.0],
        stage="test",
        best_backend="api",
    )

    assert len(results) == 1
    assert results[0].embedding_backend == "api"
    assert RecordingApiEmbeddingsStrategy.instances[0].model_name == "bge-m3"


@pytest.mark.unit
def test_phase3_fast_sweep_uses_validation_queries_and_day_available_memories(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import benchmark.gold.oracle as oracle_module
    import benchmark.memory.strategies.api_embeddings_strategy as api_embeddings
    import benchmark.memory.strategies.bm25_strategy as bm25_module
    from benchmark.gold.schema import (
        GoldDataset,
        GoldDayEvents,
        GoldExpectedResult,
        GoldMemoryEvent,
        GoldQuery,
    )
    from benchmark.workload.study_matrix import StudyExpander
    from scripts.study_runner import _run_phase3_two_stage

    events = []
    queries = []
    for day in range(6):
        memory_id = f"memory-{day}"
        events.append(
            GoldDayEvents(
                day=day,
                memory_events=[
                    GoldMemoryEvent(
                        id=memory_id,
                        type="semantic" if day == 5 else "episodic",
                        content=f"Day {day} fact",
                        importance=0.5,
                        task_id=f"task-{day}",
                    )
                ],
            )
        )
        queries.append(
            GoldQuery(
                day=day,
                query=f"query day {day}",
                task_id=f"task-{day}",
                expected=GoldExpectedResult(memory_ids=[memory_id]),
            )
        )
    dataset = GoldDataset(
        scenario="phase3-fast-sweep-test",
        description="Chronological fast-sweep regression dataset.",
        events=events,
        queries=queries,
    )
    monkeypatch.setattr(
        oracle_module.GoldOracle,
        "load_dataset",
        lambda self, *_args, **_kwargs: dataset,
    )

    class RecordingRetrievalStrategy:
        instances = []

        def __init__(self, model_name: str = "") -> None:
            self.model_name = model_name
            self.memories = []
            self.query_memories = {}
            self.instances.append(self)

        def index(self, memories) -> None:
            self.memories = list(memories)

        def retrieve(self, query, top_k=5, user_id=None):
            self.query_memories[query] = tuple(memory.id for memory in self.memories)
            return [
                (memory.id, 1.0)
                for memory in self.memories
                if user_id is None or memory.user_id == user_id
            ][:top_k]

    monkeypatch.setattr(bm25_module, "BM25Strategy", RecordingRetrievalStrategy)
    monkeypatch.setattr(
        api_embeddings,
        "ApiEmbeddingsStrategy",
        RecordingRetrievalStrategy,
    )
    expander = StudyExpander(
        memory_types=["episodic", "semantic"],
        test_holdout_fraction=1 / 6,
        query_start_fraction=1 / 6,
        query_end_fraction=4 / 6,
    )

    results = _run_phase3_two_stage(
        expander,
        scheduler=None,
        best_embed="test-embedding",
        best_backend="api",
        gold_path=tmp_path / "dataset.json",
        evaluation_horizon=6,
        test_holdout_fraction=1 / 6,
        query_start_fraction=1 / 6,
        query_end_fraction=4 / 6,
    )

    expected_query_memories = {
        "query day 1": ("memory-0", "memory-1"),
        "query day 2": ("memory-0", "memory-1", "memory-2"),
        "query day 3": ("memory-0", "memory-1", "memory-2", "memory-3"),
    }
    assert results
    assert all(result.total_queries == 3 for result in results)
    semantic_results = [result for result in results if result.memory_type == "semantic"]
    assert semantic_results
    assert all(result.recall_at_k == 0.0 for result in semantic_results)
    assert RecordingRetrievalStrategy.instances
    for strategy in RecordingRetrievalStrategy.instances:
        assert strategy.query_memories == expected_query_memories

    import scripts.generate_reports as generate_reports
    from benchmark.workload.study_aggregator import StudyAggregator

    monkeypatch.setattr(
        generate_reports,
        "DATASET_MAP",
        {3: "UnrelatedDataset", 470: "LongMemEval"},
    )
    rows = StudyAggregator(results, dataset_name="LongMemEval_oracle_gold").build_grid_table()
    assert rows[0]["total_queries"] == 3
    assert generate_reports._resolve_dataset_name(rows[0]) == "LongMemEval"


@pytest.mark.unit
def test_report_uses_explicit_dataset_name_when_query_count_is_a_partial_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.generate_reports as generate_reports

    monkeypatch.setattr(generate_reports, "DATASET_MAP", {3: "UnrelatedDataset"})

    assert generate_reports._resolve_dataset_name(
        {"total_queries": "3", "dataset_name": "LongMemEval"}
    ) == "LongMemEval"


@pytest.mark.unit
def test_phase4_uses_a_coherent_successful_phase_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import benchmark.gold.oracle as oracle_module
    import benchmark.workload.study_aggregator as aggregator_module
    import benchmark.workload.study_matrix as study_matrix
    import benchmark.workload.study_scheduler as scheduler_module
    import scripts.study_runner as runner_module
    from benchmark.workload.study_matrix import DEFAULT_DECAY, StudyCell

    phase2_result = _study_result("phase2", "colbert", 42, 0.8)
    phase2_result.embedding_model = "all-MiniLM-L6-v2"
    phase2_result.embedding_backend = "sentence-transformers"
    phase3_result = _study_result("phase3", "hybrid", 42, 0.9)
    phase3_result.embedding_model = "bge-m3"
    phase3_result.embedding_backend = "api"
    phase3_result.bm25_weight = 0.6
    phase3_result.study_phase = "phase3_hybrid_broad"
    captured_seed: dict[str, str] = {}
    captured_query_windows: list[tuple[float, float]] = []

    class RecordingExpander:
        def __init__(self, **kwargs) -> None:
            captured_query_windows.append(
                (kwargs["query_start_fraction"], kwargs["query_end_fraction"])
            )

        def describe(self, cells) -> dict[str, int]:
            return {"total_cells": len(cells)}

    class FakeAggregator:
        def __init__(self, results, **_kwargs) -> None:
            self.results = results

        def study_summary(self):
            return {
                "recommendations": {
                    "best_retrieval_strategy": "colbert",
                    "best_embedding_model": "bge-m3",
                    "best_embedding_backend": "api",
                    "best_bm25_weight": 0.6,
                }
            }

        def best_configuration_by_mean(self):
            return SimpleNamespace(result=self.results[-1])

    class FakeScheduler:
        def __init__(self, **_kwargs) -> None:
            pass

        def run(self, **_kwargs):
            return [phase2_result]

    class FakeReporter:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def write_all(self, *_args, **_kwargs):
            return {}

    class FakeGoldOracle:
        def load_dataset(self, *_args, **_kwargs):
            return _preflight_dataset()

    def run_phase3(*_args, **_kwargs):
        return [phase3_result]

    def run_phase4(
        _expander,
        _scheduler,
        strategy,
        embedding_model,
        embedding_backend,
        *_args,
        **_kwargs,
    ):
        captured_seed.update(
            strategy=strategy,
            embedding_model=embedding_model,
            embedding_backend=embedding_backend,
        )
        return []

    dataset_path = tmp_path / "gold.json"
    dataset_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(oracle_module, "GoldOracle", FakeGoldOracle)
    monkeypatch.setattr(aggregator_module, "StudyAggregator", FakeAggregator)
    monkeypatch.setattr(aggregator_module, "StudyReporter", FakeReporter)
    monkeypatch.setattr(study_matrix, "StudyExpander", RecordingExpander)
    monkeypatch.setattr(scheduler_module, "StudyScheduler", FakeScheduler)
    monkeypatch.setattr(runner_module, "_detect_memory_types", lambda *_args: ["episodic"])
    monkeypatch.setattr(runner_module, "_get_phase_cells", lambda *_args, **_kwargs: [
        StudyCell(
            memory_type="episodic",
            retrieval_strategy="colbert",
            decay=DEFAULT_DECAY,
            workload_profile="medium_qpd",
            embedding_model="all-MiniLM-L6-v2",
        )
    ])
    monkeypatch.setattr(runner_module, "_run_phase3_two_stage", run_phase3)
    monkeypatch.setattr(runner_module, "_run_phase4_two_stage", run_phase4)
    monkeypatch.setattr(runner_module, "_print_summary", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner_module, "_write_leaderboards_json", lambda *_args: None)
    monkeypatch.setattr(runner_module, "_trigger_report_generation", lambda *_args: None)

    args = SimpleNamespace(
        workload=None,
        evaluation_horizon=1,
        workers=1,
        output_dir=str(tmp_path),
        leakage_policy="warn",
        memory_types=["episodic"],
        _yaml_local_models=["all-MiniLM-L6-v2"],
        _yaml_api_models=["bge-m3"],
        _yaml_rerankers=["none"],
        _yaml_skip_models=[],
        skip_models=[],
        only_models=[],
        skip_rerankers=[],
        seeds=None,
        seed=42,
        test_holdout_fraction=0.0,
        final_test_holdout_fraction=0.0,
        allow_small_sample=True,
        ollama_url="",
        early_stop_patience=3,
        no_plots=True,
    )

    runner_module._run_single_dataset(
        args,
        dataset_path,
        phases=[2, 3, 4],
        project_root=str(tmp_path),
        run_id="phase-seed-test",
        output_dir=tmp_path,
    )

    assert captured_seed == {
        "strategy": "hybrid",
        "embedding_model": "bge-m3",
        "embedding_backend": "api",
    }
    assert captured_query_windows
    assert all(window == (0.0, 1.0) for window in captured_query_windows)
