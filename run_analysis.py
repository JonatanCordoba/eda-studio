"""Generate EDA diagnostics in Python and optionally launch the HTML dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

from app_server import serve_dashboard
from reporting import build_analysis_report, read_dataset, write_report

ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Python-based dataset diagnostics and launch the HTML results dashboard."
    )
    parser.add_argument("--input", default=str(ROOT / "data" / "dataset_test.csv"), help="CSV path (default: synthetic demo dataset).")
    parser.add_argument("--target", default="churn", help="Target column (default: churn).")
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--categorical", nargs="*", default=[], help="Force numeric-coded columns to categorical.")
    parser.add_argument("--exclude", nargs="*", default=[], help="Keep columns in EDA but exclude them from feature metrics and recommendations.")
    parser.add_argument("--output", default=str(ROOT / "reports" / "latest" / "report.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--serve", action="store_true", help="Start the local HTML dashboard after generating the report.")
    parser.add_argument("--open-browser", action="store_true", help="Open the dashboard in the default browser (requires --serve).")
    return parser


def main() -> None:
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
    print(f"Shape: {meta['rows']:,} rows × {meta['columns']:,} columns")
    print(f"Target: {args.target} ({args.task})")
    print(f"Features: {len(meta['features'])}")
    print(f"Report: {destination}")
    print("=" * 68)
    if args.serve:
        serve_dashboard(
            args.host, args.port,
            report_path=destination,
            benchmark_path=Path(destination).with_name("benchmark.json"),
            open_browser=args.open_browser,
        )


if __name__ == "__main__":
    main()
