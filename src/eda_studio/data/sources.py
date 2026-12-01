"""Data sources for EDA Studio."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TextIO

import pandas as pd


def read_csv_stream(stream: TextIO) -> pd.DataFrame:
    """Parse a seekable UTF-8 CSV and reject ambiguous column names."""
    header = next(csv.reader(stream), list[str]())
    if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
        raise ValueError("CSV header must contain unique non-empty column names")
    stream.seek(0)
    frame = pd.read_csv(stream, low_memory=False)
    if frame.empty:
        raise ValueError("Dataset is empty")
    return frame


def read_dataset(path: str | Path) -> pd.DataFrame:
    """Read a local CSV via the canonical parser."""
    source = Path(path)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        return read_csv_stream(stream)
