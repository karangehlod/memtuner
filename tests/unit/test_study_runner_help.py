from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.unit
def test_help_reports_the_runtime_phase_order() -> None:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "study_runner.py"
    result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        check=True,
        encoding="utf-8",
    )

    assert "4  Decay × lambda sweep" in result.stdout
    assert "5  Reranker comparison" in result.stdout
    assert "Reranker models to exclude from Phase 5." in result.stdout
