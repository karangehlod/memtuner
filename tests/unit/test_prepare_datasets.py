from pathlib import Path

import pytest

from scripts import prepare_datasets

pytestmark = pytest.mark.unit


def test_longmemeval_conversion_uses_profile_paths_and_supported_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[Path, Path, str]] = []

    def convert(input_path: Path, output_path: Path, scenario_name: str) -> None:
        calls.append((input_path, output_path, scenario_name))

    monkeypatch.setattr(prepare_datasets, "DATA_DIR", tmp_path)
    monkeypatch.setattr(
        "benchmark.gold.longmemeval_adapter.convert_longmemeval_to_gold", convert
    )

    output_path = prepare_datasets._convert_longmemeval("small")

    assert output_path == tmp_path / "longmemeval_small_gold.json"
    assert calls == [
        (
            tmp_path / "longmemeval" / "longmemeval_s_cleaned.json",
            output_path,
            "longmemeval_small",
        )
    ]
