"""Tests for sweep parameter wiring through the CLI."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from benchmark.application.composer import BenchmarkComposer, ComposedBenchmark
from benchmark.cli.commands.sweep_command import sweep_benchmark
from benchmark.config.schema import BenchmarkConfig
from benchmark.evaluation.recall import RecallEvaluator


def test_sweep_applies_k_and_ranking_alpha(monkeypatch, tmp_path: Path) -> None:
    captured: list[tuple[BenchmarkConfig, int | None, ComposedBenchmark]] = []

    class RecordingComposer:
        def __init__(self) -> None:
            self.delegate = BenchmarkComposer()

        def compose(
            self,
            *,
            config: BenchmarkConfig,
            dataset_path: Path | None = None,
            dataset_override=None,
            recall_k: int | None = None,
        ) -> ComposedBenchmark:
            composed = self.delegate.compose(
                config=config,
                dataset_path=dataset_path,
                dataset_override=dataset_override,
                recall_k=recall_k,
            )
            captured.append((config, recall_k, composed))
            return composed

    monkeypatch.setattr("benchmark.application.composer.BenchmarkComposer", RecordingComposer)
    dataset = Path(__file__).parents[1] / "fixtures" / "sample_gold_dataset.json"
    result = CliRunner().invoke(
        sweep_benchmark,
        [
            "--dataset", str(dataset),
            "--output", str(tmp_path),
            "--strategies", "bm25",
            "--k-values", "3",
            "--lambdas", "0",
            "--alphas", "0.75",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    config, recall_k, composed = captured[0]
    assert recall_k == 3
    assert config.policies.module_policies["episodic_store"].decay.ranking_alpha == 0.75
    assert composed.run_plan.recall_k == 3
    assert composed.scenarios[0].recall_k() == 3
    recall_evaluator = next(
        evaluator
        for evaluator in composed.runner._evaluators
        if isinstance(evaluator, RecallEvaluator)
    )
    assert recall_evaluator._top_k == 3
    assert composed.runner._memory_modules["episodic_store"]._decay_ranking_alpha == 0.75

    output = json.loads((tmp_path / "sweep_results.json").read_text(encoding="utf-8"))
    assert output["sweep_config"]["k_values"] == [3]
    assert output["results"][0]["k"] == 3
    assert output["results"][0]["alpha"] == 0.75


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--k-values", "0"),
        ("--k-values", "101"),
        ("--lambdas", "-0.01"),
        ("--lambdas", "1.01"),
        ("--alphas", "-0.01"),
        ("--alphas", "1.01"),
    ],
)
def test_sweep_rejects_out_of_range_parameter(
    option: str, value: str, tmp_path: Path
) -> None:
    dataset = Path(__file__).parents[1] / "fixtures" / "sample_gold_dataset.json"
    result = CliRunner().invoke(
        sweep_benchmark,
        ["--dataset", str(dataset), "--output", str(tmp_path), option, value],
    )

    assert result.exit_code == 2
    assert "Invalid value" in result.output
