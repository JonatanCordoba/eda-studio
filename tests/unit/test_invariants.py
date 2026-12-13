"""Analytical oracles and critical regression cases for the migrated domains."""

from __future__ import annotations

import math
from collections.abc import Iterable
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from eda_studio.data.schema import (
    column_names,
    column_series,
    dataframe_signature,
    numeric_series,
    parse_task_type,
    require_frame,
    require_series,
    string_values,
    typed_dataframe_signature,
)
from eda_studio.data.sources import read_csv_stream, read_dataset
from eda_studio.diagnostics.associations import (
    correlation_ratio,
    cramers_v_bias_corrected,
    safe_corr,
    theils_u,
)
from eda_studio.modeling.validation import materialize_cv, validate_folds
from eda_studio.reporting.storage import write_report


def test_correlations_and_undefined_inputs() -> None:
    """Check exact signed and rank relationships, plus undefined constant cases."""
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    assert math.isclose(safe_corr(x, x * -2, "pearson"), -1, rel_tol=1e-6, abs_tol=1e-12)
    assert math.isclose(safe_corr(x, x**2, "spearman"), 1, rel_tol=1e-6, abs_tol=1e-12)
    assert np.isnan(safe_corr(x, pd.Series([1.0] * 5), "pearson"))
    assert np.isnan(cramers_v_bias_corrected(x, pd.Series(["a"] * 5)))
    assert np.isnan(theils_u(x, pd.Series(["a"] * 5)))
    assert np.isnan(correlation_ratio(x, pd.Series([1.0] * 5)))


def test_validate_folds_rejects_leakage() -> None:
    """Never allow overlap or repeated entities across a validation boundary."""
    folds = [(np.array([0, 1]), np.array([2, 3])), (np.array([2, 3]), np.array([0, 1]))]
    validate_folds(folds, 4, np.array(["a", "a", "b", "b"]))
    with pytest.raises(ValueError, match=r"^Group leakage between train and test folds$"):
        validate_folds(folds, 4, np.array(["a", "b", "a", "b"]))
    with pytest.raises(ValueError, match=r"^Train and test indices overlap$"):
        validate_folds([(np.array([0, 1]), np.array([1, 2])), folds[1]], 4, None)
    with pytest.raises(ValueError, match=r"^Invalid or repeated fold indices$"):
        validate_folds([(np.array([0, 0]), np.array([1])), folds[1]], 4, None)
    with pytest.raises(
        ValueError, match=r"^The supplied CV splitter must generate at least 2 folds\.$"
    ):
        validate_folds(folds[:1], 4, None)


@pytest.mark.parametrize("prefix", ["", "\ufeff"])
def test_csv_duplicate_headers(tmp_path: Path, prefix: str) -> None:
    """Prevent silently mangled duplicate source column names."""
    source = tmp_path / "bad.csv"
    source.write_text(f"{prefix}a,a\n1,2\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"^CSV header must contain unique non-empty column names$"
    ):
        read_dataset(source)


def test_atomic_report_rejects_nonfinite(tmp_path: Path) -> None:
    """A failed strict JSON write must preserve the previously valid report."""
    path = tmp_path / "report.json"
    write_report({"valid": 1}, path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        write_report({"invalid": float("nan")}, path)
    assert path.read_bytes() == before


def test_tabular_type_boundaries() -> None:
    """Validate column labels, uniqueness and numeric conversion without modifying input."""
    frame = pd.DataFrame({"value": ["1", "bad", "3"]})
    assert column_names(frame) == ["value"]
    converted = numeric_series(column_series(frame, "value"))
    assert converted.iloc[0] == 1
    assert pd.isna(converted.iloc[1])
    assert frame.iloc[1, 0] == "bad"
    with pytest.raises(ValueError, match="unique series"):
        column_series(pd.DataFrame([[1, 2]], columns=pd.Index(["x", "x"])), "x")
    with pytest.raises(ValueError, match=r"^Column names must be strings\.$"):
        column_names(pd.DataFrame([[1]], columns=pd.Index([1])))
    assert parse_task_type("classification") == "classification"
    assert parse_task_type("regression") == "regression"
    with pytest.raises(ValueError, match=r"^task_type must be 'classification' or 'regression'\.$"):
        parse_task_type("invalid")


class LegacySplitter:
    """Two-argument custom splitter retained for ungrouped datasets."""

    def split(
        self, X: pd.DataFrame, y: pd.Series[Any], /
    ) -> Iterable[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Return two deterministic, disjoint folds with both target classes."""
        assert X.to_dict("list") == {"x": [1, 2, 3, 4]}
        assert y.tolist() == [0, 1, 0, 1]
        yield np.array([0, 1], dtype=np.intp), np.array([2, 3], dtype=np.intp)
        yield np.array([2, 3], dtype=np.intp), np.array([0, 1], dtype=np.intp)


def test_legacy_splitter_does_not_discard_group_identities() -> None:
    """Permit legacy ungrouped calls but never silently drop supplied groups."""
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "target": [0, 1, 0, 1]})
    X = require_frame(frame[["x"]])
    y = column_series(frame, "target")
    positions = np.arange(4, dtype=np.intp)
    cv = LegacySplitter()
    _, folds = materialize_cv(frame, X, y, "target", "classification", positions, 2, 42, cv, None)
    assert len(folds) == 2
    with pytest.raises(
        ValueError, match=r"^The supplied splitter does not accept group identities\.$"
    ):
        materialize_cv(frame, X, y, "target", "classification", positions, 2, 42, cv, [1, 1, 2, 2])


def test_report_indexing_boundaries() -> None:
    """Narrow indexing results and reject non-string report labels."""
    frame = pd.DataFrame({"label": ["a", "b"]})
    series = column_series(frame, "label")
    assert require_frame(frame) is frame
    assert require_series(series) is series
    assert string_values(series) == ["a", "b"]
    with pytest.raises(TypeError, match=r"^Expected a pandas DataFrame\.$"):
        require_frame(series)
    with pytest.raises(TypeError, match=r"^Expected a pandas Series\.$"):
        require_series(frame)
    with pytest.raises(TypeError, match=r"^Expected a string-valued Series\.$"):
        string_values(pd.Series([1]))


def test_atomic_report_preserves_destination_when_temp_creation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve the last report when the filesystem cannot allocate a replacement."""
    from eda_studio.reporting import storage

    path = tmp_path / "report.json"
    write_report({"valid": 1}, path)
    before = path.read_bytes()
    existing = set(tmp_path.iterdir())

    def unavailable(**options: object) -> None:
        """Simulate a failure before any temporary path exists."""
        raise OSError("temporary file unavailable")

    monkeypatch.setattr(storage, "TemporaryDirectory", unavailable)
    with pytest.raises(OSError, match="temporary file unavailable"):
        write_report({"valid": 2}, path)
    assert path.read_bytes() == before
    assert set(tmp_path.iterdir()) == existing


def test_atomic_report_cleans_temp_when_replacement_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the old report and remove the temporary file when atomic replacement fails."""
    path = tmp_path / "report.json"
    write_report({"valid": 1}, path)
    before = path.read_bytes()
    existing = set(tmp_path.iterdir())

    def unavailable(source: Path, target: str | Path) -> Path:
        """Reject only the atomic replacement, after the new contents were written."""
        assert source.parent.parent == tmp_path
        assert source.read_text(encoding="utf-8").strip()
        assert Path(target) == path
        raise OSError("replacement denied")

    monkeypatch.setattr(Path, "replace", unavailable)
    with pytest.raises(OSError, match="replacement denied"):
        write_report({"valid": 2}, path)
    assert path.read_bytes() == before
    assert set(tmp_path.iterdir()) == existing


@pytest.mark.parametrize("text", ["", "\n", "x,  \n1,2\n"])
def test_csv_rejects_missing_or_blank_header(text: str) -> None:
    """Produce an input error for empty streams and unnamed CSV columns."""
    with pytest.raises(
        ValueError, match=r"^CSV header must contain unique non-empty column names$"
    ):
        read_csv_stream(StringIO(text))


def test_csv_preserves_fields_in_utf8_bom_and_quoted_crlf(tmp_path: Path) -> None:
    """Keep quoted line breaks and decode UTF-8 while ignoring the initial BOM."""
    sample = tmp_path / "observations.csv"
    sample.write_bytes('\ufeff"species","notes"\r\n"águila","first\r\nsecond"\r\n'.encode())
    assert read_dataset(sample).to_dict("records") == [
        {"species": "águila", "notes": "first\r\nsecond"}
    ]


def test_csv_infers_mixed_column_types_across_all_rows() -> None:
    """Keep numeric-looking tokens as strings when a later row establishes mixed data."""
    # Use enough input to span the pinned pandas C reader's inference chunks.
    sample = StringIO("code,value\n" + "005,17\n" * (2**19) + "misc,18\n")
    result = read_csv_stream(sample)
    codes = column_series(result, "code")
    values = column_series(result, "value")
    assert (codes.iat[0], codes.iat[-1]) == ("005", "misc")
    assert (values.iat[0], values.iat[-1]) == (17, 18)


def test_dataframe_signature_identifies_values_labels_types_and_index() -> None:
    """Invalidate benchmark reuse when data, schema, row order or index changes."""
    frame = pd.DataFrame({"code": ["p", "q"], "value": [1, 2]}, index=pd.Index([7, 9]))
    original = dataframe_signature(frame)
    # Preserve the signature used by previously written reports on the locked pandas release.
    assert original == "15e4a667264905f4f1467f7dfc7ff27aa0ed75b66181738ac7bf470966ca2222"
    assert dataframe_signature(frame.copy(deep=True)) == original
    for other in (
        frame.assign(value=[1, 3]),
        frame.rename(columns={"code": "group"}),
        frame.astype({"value": float}),
        frame.iloc[::-1],
        frame.set_axis(pd.Index([9, 7]), axis="index"),
        require_frame(frame[["value", "code"]]),
    ):
        assert dataframe_signature(require_frame(other)) != original


def test_typed_signature_keeps_object_label_types_and_positions_distinct() -> None:
    """Text and numeric values with the same display label have distinct identities."""
    variants = ([1, 1], ["1", "1"], [1, "1"], ["1", 1])
    frames = [pd.DataFrame({"label": pd.Series(values, dtype=object)}) for values in variants]
    signatures = {typed_dataframe_signature(frame, dataframe_signature(frame)) for frame in frames}
    assert len(signatures) == len(variants)
