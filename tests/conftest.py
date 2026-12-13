"""Shared opt-in fixtures for portable report verification."""

from pathlib import Path
from typing import IO, Any

import pytest


@pytest.fixture
def ascii_text_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Emulate an ASCII locale for implicit text file I/O without changing the process locale."""
    original = Path.open

    def open_with_ascii_default(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[Any]:
        """Keep explicit encodings and binary file I/O unchanged."""
        if "b" not in mode and encoding in (None, "locale"):
            encoding = "ascii"
        return original(path, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", open_with_ascii_default)
