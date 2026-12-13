"""Installed command-line entry points for EDA Studio."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from eda_studio.config import DEMO_DATA, OUTPUT_DIR


def build_parser() -> argparse.ArgumentParser:
    """Build the analysis command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Run Python-based dataset diagnostics and launch the HTML results dashboard."
    )
    parser.add_argument(
        "--input", default=str(DEMO_DATA), help="CSV path (default: synthetic demo dataset)."
    )
    parser.add_argument("--target", default="churn", help="Target column (default: churn).")
    parser.add_argument(
        "--task", choices=["classification", "regression"], default="classification"
    )
    parser.add_argument(
        "--categorical", nargs="*", default=[], help="Force numeric-coded columns to categorical."
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="Keep columns in EDA but exclude them from feature metrics and recommendations.",
    )
    parser.add_argument("--output", default=str(OUTPUT_DIR / "report.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the local HTML dashboard after generating the report.",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the dashboard in the default browser (requires --serve).",
    )
    return parser


def main() -> None:
    """Run the selected application entry point."""
    warnings.simplefilter("error")
    from eda_studio.application import build_analysis_report
    from eda_studio.data.sources import read_dataset
    from eda_studio.reporting.storage import write_report
    from eda_studio.server import serve_dashboard

    args = build_parser().parse_args()
    if args.open_browser and not args.serve:
        raise SystemExit("--open-browser requires --serve.")
    frame = read_dataset(args.input)
    report = build_analysis_report(
        frame,
        args.target,
        args.task,
        categorical_features=args.categorical,
        excluded_features=args.exclude,
        source_name=args.input,
        benchmark_path=Path(args.output).with_name("benchmark.json").resolve(),
    )
    destination = write_report(report, args.output)
    meta = report["meta"]
    print("=" * 68)
    print("DATASET DIAGNOSTICS COMPLETE — NO MODEL TRAINING OR CV EXECUTED")
    print(f"Source: {args.input}")
    print(f"Shape: {meta['rows']:,} rows \u00d7 {meta['columns']:,} columns")
    print(f"Target: {args.target} ({args.task})")
    print(f"Features: {len(meta['features'])}")
    print(f"Report: {destination}")
    print("=" * 68)
    if args.serve:
        serve_dashboard(
            args.host,
            args.port,
            report_path=destination,
            benchmark_path=Path(destination).with_name("benchmark.json"),
            open_browser=args.open_browser,
        )


def benchmark_main() -> None:
    """Run an explicitly requested benchmark."""
    warnings.simplefilter("error")
    from eda_studio.application import run_benchmark
    from eda_studio.data.sources import read_dataset

    parser = argparse.ArgumentParser(
        description="Run explicit leakage-aware baseline cross-validation."
    )
    parser.add_argument("--input", default=str(DEMO_DATA))
    parser.add_argument(
        "--source-name",
        help="Display name to store in the report when input is a temporary upload.",
    )
    parser.add_argument("--target", default="churn")
    parser.add_argument(
        "--task", choices=["classification", "regression"], default="classification"
    )
    parser.add_argument("--categorical", nargs="*", default=[])
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="Columns kept in EDA but excluded from benchmark predictors.",
    )
    parser.add_argument(
        "--group-column",
        help="Optional entity/group column. It is excluded from predictors and used with GroupKFold.",
    )
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--tree-estimators", type=int, default=200)
    parser.add_argument("--output", default=str(OUTPUT_DIR / "benchmark.json"))
    parser.add_argument("--report-output", default=str(OUTPUT_DIR / "report.json"))
    args = parser.parse_args()

    frame = read_dataset(args.input)
    try:
        result, destination, report_path = run_benchmark(
            frame,
            args.target,
            args.task,
            source_name=args.source_name or args.input,
            categorical=args.categorical,
            exclude=args.exclude,
            group_column=args.group_column,
            cv_splits=args.cv_splits,
            tree_estimators=args.tree_estimators,
            output=Path(args.output),
            report_output=Path(args.report_output),
        )
    except ValueError as exc:
        raise SystemExit(f"Benchmark could not be run: {exc}") from None
    print("Baseline CV complete. These are experiments run by explicit CLI request:")
    print(result.scores.to_string(index=False))
    print(f"Saved: {destination}")
    print(f"Refreshed dashboard report: {report_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "benchmark":
        del sys.argv[1]
        benchmark_main()
    else:
        main()
