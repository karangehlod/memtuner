"""Console output encoding for the CLI and the standalone runner scripts.

MemTuner's reports use box-drawing and status glyphs (`╔`, `─`, `✓`, `✗`).
Windows defaults a piped or file-redirected stdout to the ANSI code page
(cp1252), which cannot encode them, so printing a report into a log file or a
CI step raised ``UnicodeEncodeError``. An interactive console is already UTF-8
and must be left alone.

Call :func:`ensure_utf8_stdio` once at each process entry point.
"""

from __future__ import annotations

import codecs
import contextlib
import sys


def ensure_utf8_stdio() -> None:
    """Retune non-UTF-8 ``stdout``/``stderr`` to UTF-8 where possible.

    No-ops for streams that are already UTF-8, that report no encoding, or that
    cannot be reconfigured (captured or wrapped streams, which are not the
    redirected-console case this guards against).
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            continue
        encoding = getattr(stream, "encoding", None)
        if encoding:
            try:
                if codecs.lookup(encoding).name == "utf-8":
                    continue
            except LookupError:
                pass
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        # A stream backed by a closed or unusual handle cannot be retuned;
        # keeping the original encoding is better than failing the command.
        with contextlib.suppress(OSError, ValueError):
            reconfigure(encoding="utf-8")
