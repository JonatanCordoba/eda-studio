"""Explicitly run baseline CV experiments and persist results for the dashboard.

This command is separate from ``run_analysis.py`` and runs only after an
explicit request: directly from the CLI or through the dashboard's Benchmark
button. It is never run during diagnostics or merely by opening the recommendation tab.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.model_selection import GroupKFold

from eda_studio import benchmark_candidates
from reporting import dataframe_signature, read_dataset, write_report, build_analysis_report

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run explicit leakage-aware baseline cross-validation.")
    parser.add_argument("--input", default=str(ROOT / "data" / "dataset_test.csv"))
    parser.add_argument("--source-name", help="Display name to store in the report when input is a temporary upload.")
    parser.add_argument("--target", default="churn")
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--categorical", nargs="*", default=[])
    parser.add_argument("--exclude", nargs="*", default=[], help="Columns kept in EDA but excluded from benchmark predictors.")
    parser.add_argument("--group-column", help="Optional entity/group column. It is excluded from predictors and used with GroupKFold.")
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--tree-estimators", type=int, default=200)
    parser.add_argument("--output", default=str(ROOT / "reports" / "latest" / "benchmark.json"))
    parser.add_argument("--report-output", default=str(ROOT / "reports" / "latest" / "report.json"))
    args = parser.parse_args()

    frame = read_dataset(args.input)
    if args.target not in frame:
        raise SystemExit(f"Target {args.target!r} does not exist in {args.input}.")
    excluded = list(args.exclude)
    unknown_excluded = [column for column in excluded if column not in frame.columns]
    if unknown_excluded:
        raise SystemExit(f"Excluded columns not found: {unknown_excluded}")
    if args.target in excluded:
        raise SystemExit("The target column cannot be excluded.")
    features = [column for column in frame.columns if column != args.target and column not in excluded]
    groups = None
    cv = None
    if args.group_column:
        if args.group_column not in frame.columns:
            raise SystemExit(f"Group column {args.group_column!r} not found.")
        groups = frame[args.group_column].to_numpy()
        if args.group_column in features:
            features.remove(args.group_column)
        if args.group_column not in excluded:
            excluded.append(args.group_column)
        cv = GroupKFold(n_splits=args.cv_splits)

    try:
        result = benchmark_candidates(
            frame, features, args.target, args.task,
            categorical_features=[col for col in args.categorical if col in features],
            cv_splits=args.cv_splits,
            tree_estimators=args.tree_estimators,
            cv=cv,
            groups=groups,
        )
    except ValueError as exc:
        raise SystemExit(f"Benchmark could not be run: {exc}") from None
    payload = {
        "data_signature": dataframe_signature(frame),
        "target": args.target,
        "target_type": args.task,
        "categorical_features": sorted(col for col in args.categorical if col in features),
        "excluded_features": sorted(excluded),
        "scores": json.loads(result.scores.to_json(orient="records")),
        "summary": result.summary,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("Baseline CV complete. These are experiments run by explicit CLI request:")
    print(result.scores.to_string(index=False))
    print(f"\nSaved: {destination}")

    # Refresh the dashboard report so it can display only CV results tied to this
    # exact dataset signature, target and task.
    report = build_analysis_report(
        frame, args.target, args.task,
        categorical_features=[col for col in args.categorical if col in features],
        excluded_features=excluded,
        source_name=args.source_name or args.input,
        benchmark_path=destination,
    )
    report_path = write_report(report, args.report_output)
    print(f"Refreshed dashboard report: {report_path}")


if __name__ == "__main__":
    main()
