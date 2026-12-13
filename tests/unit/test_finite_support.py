"""Check source buffer ownership and finite analytical support."""

import json
import math
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from eda_studio.application import build_analysis_report
from eda_studio.contracts import DiagnosticReport
from eda_studio.data import schema
from eda_studio.diagnostics import profiling
from eda_studio.diagnostics.associations import (
    correlation_ratio,
    mutual_information_scores,
    safe_corr,
)
from eda_studio.diagnostics.distributions import distribution_for_column, scale_extreme_series


def test_original_profile_buffer_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow per-column scaling but reject eager duplication of a wide numeric source."""
    values = np.arange(4096 * 16, dtype=np.float64).reshape(4096, 16)
    values.flags.writeable = False
    frame = pd.DataFrame(values, columns=[f"x{i}" for i in range(16)], copy=False)
    frame["large"] = [-1e200, 1e200] * 2048
    original = frame.copy()
    copy_frame = pd.DataFrame.copy

    def observe_copy(source: pd.DataFrame, deep: bool = True) -> pd.DataFrame:
        """Ensure frame-level copies share the immutable ordinary columns."""
        result = copy_frame(source, deep=deep)
        if source is frame:
            for name in original.columns[:-1]:
                assert np.shares_memory(result[name].to_numpy(), values)
        return result

    monkeypatch.setattr(pd.DataFrame, "copy", observe_copy)
    diagnostic = Mock(
        spec=DiagnosticReport,
        column_report=pd.DataFrame(),
        feature_report=pd.DataFrame(),
        pair_report=pd.DataFrame(),
        summary={},
    )
    report, *_ = profiling.overview(frame, "x0", "regression", None, [], diagnostic)
    summary = {row["Feature"]: row for row in report["describe"]}
    pd.testing.assert_frame_equal(frame, original)
    assert summary["x0"]["mean"] == 32760.0
    assert math.isclose(summary["large"]["std"], 1e200 * math.sqrt(4096 / 4095))


@pytest.mark.parametrize(
    "dtype",
    [
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
        "Float32",
        "Float64",
    ],
)
def test_nullable_numeric_pairs_and_fractional_median(dtype: str) -> None:
    """Preserve duplicate row labels and impute fractional medians only for MI."""
    index = pd.Index([7, 7, 4, 5, 9, 1, 8, 2, 3])
    source = pd.Series([0, 1, 2, 3, None, 4, 5, 6, 7], dtype=dtype, index=index)
    original = source.copy()
    y = pd.Series(range(9), index=index, dtype=float)
    groups = pd.Series(list("aaaaxbbbb"), index=index)
    assert math.isclose(safe_corr(source, source, "pearson"), 1.0)
    assert math.isclose(correlation_ratio(groups, source), math.sqrt(32 / 42))
    expected = pd.DataFrame({"x": source.astype(float).fillna(3.5)})
    actual = pd.DataFrame({"x": source})
    assert mutual_information_scores(
        actual, y, ["x"], [], "regression", 3, 42
    ) == mutual_information_scores(expected, y, ["x"], [], "regression", 3, 42)
    pd.testing.assert_series_equal(source, original)


def test_sparse_conversion_budget_and_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the combined sparse expansion before permitting a single dense column."""
    source = pd.Series([0, 1, 0, 3], dtype=pd.SparseDtype("int16", 0), index=[5, 6, 5, 9])
    source.name = "measurement"
    frame = pd.DataFrame({"x": source, "y": source})
    monkeypatch.setattr(schema, "MAX_SPARSE_BYTES", 32)
    dense = schema.numeric_series(source)
    assert dense.tolist() == [0, 1, 0, 3] and dense.index.equals(source.index)
    assert isinstance(dense.dtype, np.dtype)
    assert dense.name == "measurement"
    scaled, power = scale_extreme_series(dense)
    assert power == 0 and scaled.name == "measurement"
    if np.dtype(np.longdouble).itemsize > 8:
        with pytest.raises(ValueError, match="Sparse.*limit"):
            schema.check_sparse_budget(4, [pd.SparseDtype(np.longdouble, 0)])
    with pytest.raises(ValueError, match="Sparse.*limit"):
        schema.validate_inputs(frame, ["x"], "y", "regression")
    with pytest.raises(ValueError, match="Sparse.*limit"):
        schema.numeric_series(pd.concat([source, source]))
    with pytest.raises(TypeError, match="real"):
        schema.numeric_series(pd.Series([1 + 2j]))


@pytest.mark.parametrize("fill", [0.0, np.nan, np.inf, -np.inf, 3.0])
@pytest.mark.parametrize(
    "sample",
    [
        [0, np.inf, 0, -np.inf, 3, np.nan, 2, 1],
        [np.inf, -np.inf, -np.inf],
        [np.nan, np.nan],
        [3.0] * 4,
        [1e308] * 4,
        [-1.79e308, 1.79e308],
        [0, 0, 1e-300, -1e-300],
    ],
)
def test_sparse_histogram_support(sample: list[float], fill: float) -> None:
    """Reconcile each sign, actual missingness and all finite bins including implicit values."""
    dense = pd.Series(sample, dtype=float)
    sparse = dense.astype(pd.SparseDtype(float, fill))
    original = sparse.copy()
    result = distribution_for_column(sparse, is_target=False, task_type="regression")
    assert result == distribution_for_column(dense, is_target=False, task_type="regression")
    assert result["positive_infinity"] == sample.count(np.inf)
    assert result["negative_infinity"] == sample.count(-np.inf)
    assert result["missing"] == sum(map(math.isnan, sample))
    finite = sorted(filter(math.isfinite, sample))
    assert result["count"] == sum(entry["count"] for entry in result["bins"]) == len(finite)
    if not finite:
        assert result["box"] is None and result["undefined"]["box"] == "no_finite_observations"
    else:
        box = result["box"]
        assert (box["min"], box["max"]) == (finite[0], finite[-1])
        if finite == [3.0] * 4:
            assert [(b["left"], b["right"], b["count"]) for b in result["bins"]] == [
                (2.5, 3.0, 0),
                (3.0, 3.5, 4),
            ]
        if finite == [1e308] * 4:
            assert len(result["bins"]) == 1
            assert result["bins"][0]["left"] == result["bins"][0]["right"] == 1e308
        if len(finite) == 5:
            assert (box["median"], box["mean"]) == (1.0, 1.2)
        if len(finite) == 2:
            assert box["median"] == 0
            for key in ("std", "lower_iqr_fence", "upper_iqr_fence"):
                assert box[key] is None and result["undefined"][key] == "outside_float_range"
    json.dumps(result, allow_nan=False)
    pd.testing.assert_series_equal(sparse, original)


@pytest.mark.parametrize(
    "dtype", ["float64", "Float64", pd.SparseDtype(float, 0.0), pd.SparseDtype(float, np.inf)]
)
def test_original_numeric_accounting(dtype: str | pd.SparseDtype) -> None:
    """Keep raw signs, true missingness and per-column analytical support independent."""
    frame = pd.DataFrame(
        {
            "x": pd.Series([0, np.inf, -np.inf, None, 1, 2, 3, 4], dtype=dtype),
            "empty": [np.inf, -np.inf, np.nan, np.nan] * 2,
            "singleton": [np.nan] * 7 + [0.0],
            "category": ["a", "b"] * 4,
            "date": pd.date_range("2025-01-01", periods=8),
            "target": [0, 1] * 4,
        }
    )
    source = frame.copy()
    report = build_analysis_report(
        frame,
        "target",
        "classification",
        excluded_features=["empty", "singleton", "date"],
        benchmark_path=None,
    )
    pd.testing.assert_frame_equal(frame, source)
    json.dumps(report, allow_nan=False)
    overview = report["overview"]
    assert overview["shape"] == [8, 6] and overview["quality"]["missing_cells"] == 12
    assert [row["x"] for row in overview["head"]] == [0.0, "+Infinity", "-Infinity", None, 1.0]
    assert report["associations"]["summary"]["n_rows_used"] == 8
    rows = {item["Feature"]: item for item in overview["describe"]}
    assert rows["category"]["unique"] == 2
    assert rows["date"]["min"].startswith("2025-01-01")
    x = rows["x"]
    assert (x["count"], x["missing"], x["positive_infinity"], x["negative_infinity"]) == (
        5,
        1,
        1,
        1,
    )
    assert (x["min"], x["25%"], x["75%"], x["max"]) == (0, 1, 3, 4)
    assert x["mean"] == x["50%"] == 2.0 and math.isclose(x["std"], math.sqrt(2.5))
    assert rows["empty"]["mean"] is None and rows["empty"]["undefined"] == "no_finite_observations"
    assert (
        rows["singleton"]["std"] is None
        and rows["singleton"]["undefined"] == "insufficient_support"
    )
    assert rows["singleton"]["mean"] == 0.0


def test_extreme_dispersion_outside_float_range() -> None:
    """Retain finite extrema and give an explicit reason for overflow in the sample SD."""
    frame = pd.DataFrame({"x": [1.79e308, -1.79e308, np.inf, np.nan] * 4, "target": [1, 0] * 8})
    report = build_analysis_report(frame, "target", "classification", benchmark_path=None)
    summary = report["overview"]["describe"][0]
    assert summary["std"] is None and summary["undefined"] == "outside_float_range"
    assert (summary["min"], summary["max"]) == (-1.79e308, 1.79e308)
    assert any(
        row["metric"] == "Std" and row["code"] == "outside_float_range" and row["support"] == 8
        for row in report["associations"]["summary"]["findings"]
        if "metric" in row
    )
    json.dumps(report, allow_nan=False)


def test_unverified_numeric_extension_is_not_coerced() -> None:
    """A numeric dtype alone must not grant an unknown array a conversion contract."""
    unknown = Mock(spec=pd.Series, dtype=pd.Float64Dtype(), array=object())
    with pytest.raises(TypeError, match="Unsupported numerical extension dtype"):
        schema.numeric_series(unknown)
    assert schema.numeric_series(pd.Series(["1", None], dtype="string")).iloc[0] == 1


@pytest.mark.parametrize("sparse", [False, True])
def test_extended_finite_support(sparse: bool) -> None:
    """Reject either sign beyond binary64 without treating real infinities as overflow."""
    limit = np.longdouble(np.finfo(float).max)
    data = np.array([limit, -limit, 0, np.nan, np.inf, -np.inf], dtype=np.longdouble)
    dtype = pd.SparseDtype(np.longdouble, 0) if sparse else np.dtype(np.longdouble)
    series = pd.Series(data, dtype=dtype)
    item = distribution_for_column(series, is_target=False, task_type="regression")
    assert (item["count"], item["missing"]) == (3, 1)
    assert (item["positive_infinity"], item["negative_infinity"]) == (1, 1)
    assert (item["box"]["min"], item["box"]["max"]) == (-limit, limit)
    if np.finfo(np.longdouble).max > limit:
        for sign in (1, -1):
            outside = np.nextafter(limit, np.longdouble(np.inf)) * sign
            sample = pd.Series(np.array([outside, 0, np.inf, -np.inf]), dtype=dtype)
            original = sample.copy()
            with pytest.raises(ValueError, match="float64"):
                distribution_for_column(sample, is_target=False, task_type="regression")
            pd.testing.assert_series_equal(sample, original)


def test_record_conversion_rejects_colliding_json_keys() -> None:
    """Reject a record before a NUL-truncated JSON key can silently discard a column."""
    frame = pd.DataFrame({"a": [1.25], "a\x00suffix": [9.5], "target": [0]})
    with pytest.raises(ValueError):
        # Exercise the converter directly because the preview also checks column alignment.
        profiling._records(frame)  # pyright: ignore[reportPrivateUsage]
