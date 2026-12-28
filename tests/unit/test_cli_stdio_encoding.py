"""CLI console output must survive a non-UTF-8 stdout.

`memtuner doctor` prints box-drawing characters. On Windows a redirected
stdout defaults to cp1252, which cannot encode them, so the documented first
step of the workflow died with UnicodeEncodeError whenever output was piped
or sent to a file (including CI logs).
"""

from __future__ import annotations

import io

import pytest

from benchmark.common.stdio import ensure_utf8_stdio as _ensure_utf8_stdio

# Characters the doctor and study runners actually print.
CLI_OUTPUT_SAMPLE = "╔══ ✓ ─ × — │ ✗ ╗"


def _cp1252_stream() -> io.TextIOWrapper:
    """A text stream behaving like a redirected Windows stdout."""
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252", newline="")


@pytest.mark.unit
def test_cp1252_stream_cannot_encode_cli_output_before_fix() -> None:
    """Guards the premise: this is genuinely unencodable, not a strawman."""
    stream = _cp1252_stream()

    with pytest.raises(UnicodeEncodeError):
        stream.write(CLI_OUTPUT_SAMPLE)
        stream.flush()


@pytest.mark.unit
def test_ensure_utf8_stdio_makes_cli_output_encodable(monkeypatch) -> None:
    stream = _cp1252_stream()
    monkeypatch.setattr("sys.stdout", stream)
    monkeypatch.setattr("sys.stderr", _cp1252_stream())

    _ensure_utf8_stdio()

    import sys

    sys.stdout.write(CLI_OUTPUT_SAMPLE)
    sys.stdout.flush()

    assert sys.stdout.encoding.lower().replace("-", "") == "utf8"


@pytest.mark.unit
def test_ensure_utf8_stdio_leaves_utf8_streams_alone(monkeypatch) -> None:
    """A console already on UTF-8 must not be reconfigured."""
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="")
    monkeypatch.setattr("sys.stdout", stream)
    monkeypatch.setattr("sys.stderr", stream)

    _ensure_utf8_stdio()

    import sys

    assert sys.stdout is stream


@pytest.mark.unit
def test_ensure_utf8_stdio_tolerates_streams_without_reconfigure(monkeypatch) -> None:
    """pytest's captured stdout and other wrappers may lack reconfigure()."""

    class PlainStream:
        encoding = "cp1252"

        def write(self, text: str) -> int:
            return len(text)

    monkeypatch.setattr("sys.stdout", PlainStream())
    monkeypatch.setattr("sys.stderr", PlainStream())

    _ensure_utf8_stdio()  # must not raise
