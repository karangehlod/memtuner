from __future__ import annotations

from pathlib import Path

import pytest

from benchmark.cli.commands.doctor_command import _holdout_scorability


@pytest.mark.unit
def test_holdout_scorability_ignores_list_root_json(tmp_path: Path) -> None:
    dataset_path = tmp_path / "list_dataset.json"
    dataset_path.write_text("[]", encoding="utf-8")

    assert _holdout_scorability(dataset_path) is None
