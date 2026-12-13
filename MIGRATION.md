# EDA Studio — architecture migration candidate

**Status: foundation acceptance pending.** The migrated package derives from the published software 0.1.0 baseline at [a27c521f](https://github.com/JonatanCordoba/eda-studio/tree/a27c521f5f1c2c45800ca293c43d76fadb880cf0). Governance uses Master Prompt 1.3.0 and Architecture Specification 1.1.0. The local lock retains the baseline runtime graph and uses the approved pytest 9.0.3 development pin.

## Intentional breaking changes

| Previous | Candidate |
|---|---|
| `uv run python run_analysis.py --serve --open-browser` | `uv run eda-studio --serve --open-browser` |
| `uv run python run_benchmarks.py --target churn --task classification` | `uv run eda-studio-benchmark --target churn --task classification` |
| `eda_studio.py` | `src/eda_studio/contracts.py`, `data/schema.py`, `diagnostics/`, `modeling/`, `application.py` |
| `reporting.py` | `data/sources.py`, `diagnostics/profiling.py`, `diagnostics/distributions.py`, `reporting/builders.py`, `reporting/storage.py`, `application.py` |
| `recommendations.py` | `modeling/recommendations.py` |
| `app_server.py` | `eda_studio.server` |
| root `index.html` | `eda_studio/web/{index.html,styles.css,app.js}` |
| root demo CSV/report | single packaged copies at `src/eda_studio/resources/` |
| old direct imports | explicit domain imports; no compatibility wrappers |
| root `.egg-info` | removed from generated copy and ignored |

The installed CLI names and the HTTP routes `/api/health`, `/api/report`, `/api/analyze`, `/api/benchmark` are retained. Output paths default to `reports/latest/` relative to the current working directory, not the source location. The packaged demo report is the original illustrative report, not newly validated against the migration. Use a fresh output directory when checking migrated behavior. Retain existing reports as historical artifacts.

An explicit benchmark commits its two JSON outputs together for EDA Studio readers. Keep the hidden publication files next to the outputs on a local filesystem with advisory locking and durable atomic renames. After an interrupted publication, the dashboard and benchmark cache continue to read the previous generation until a commit marker exists. The next writer recovers each affected artifact. A reader opening the raw export paths directly can see individual replacements during a write. The dashboard report contains its own complete benchmark snapshot for consumers that need a single file.

New diagnostic and benchmark summary findings identify applicable unavailable results by metric, scope, reason code and usable support. Numeric distributions report unavailable box summaries and moments in their `undefined` map. The sample standard deviation of a singleton and the standardized moments of a constant sample serialize as null. A constant sample with at least two observations still has zero sample deviation. Existing historical report files remain readable.

Undefined association/MI values in internal DataFrames use NaN, converted to JSON null; undefined Cramér's V and constant-target Theil's U no longer falsely imply independence. Group metadata without an explicit group-aware splitter is rejected; split indices, group disjointness, class support and TimeSeriesSplit row ordering are checked. Unexpected MI and estimator failures propagate rather than silently producing successful scores. Explicit pairwise truncation and reduced-fold metadata replace legacy warnings. The source reader rejects ambiguous CSV headers, the HTTP server serves only packaged assets, local host/origin controls are added, and JSON artifact writes use atomic replacement. These are candidate changes needing regression and adversarial tests. Exact timestamp-based temporal invariants, complete DI composition and RSE implementation remain subject to separate scope and verification. The roadmap for transformation/export, future task families and configurable exhaustive/adaptive execution is intentionally not implemented merely to create folders.

## Local verification (Python 3.12.1)

Run verification from the migrated checkout with uv 0.13.10, Python 3.12.1 and Node 22.16.0. Install Playwright Chromium from the locked development environment. The runtime-only installation uses the published Python package distributions and the locally built wheel.

```bash
set -euo pipefail
uv python install 3.12.1
uv lock --check
uv sync --locked --all-extras
uv run --locked python -c 'import sys; assert sys.version_info[:3] == (3, 12, 1)'
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright --warnings
bash -n setup.sh
node --check src/eda_studio/web/app.js
uv run --locked playwright install chromium
verification_run=$(mktemp -d "$PWD/artifacts/verify-XXXXXXXX")
export PYTHONWARNINGS=error OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export COVERAGE_FILE="$verification_run/coverage.data"
uv run --locked coverage run -m pytest -q -ra
uv run --locked coverage json -o "$verification_run/coverage.json"
uv run --locked python scripts/coverage_gate.py "$verification_run/coverage.json"
```

Run a complete independent campaign once focused mutation remediation is complete and the candidate is frozen. The runner stages a fresh copy, records the input hashes and keeps the run log, result list, instrumented source, worker evidence and raw metadata together.

```bash
mutation_run="$verification_run/mutation"
uv run --locked python scripts/run_mutation_campaign.py "$mutation_run" --workers 16
uv run --locked python scripts/mutation_gate.py \
  --report "$mutation_run/results.txt" \
  --metadata "$mutation_run/workspace/mutants" \
  --manifest "$mutation_run/manifest.json"
```

Use repeatable `--select` flags for exact-ID development runs and a new directory each time. The acceptance gate requires a complete full run with no selections. Use `--dispositions` only with a reviewed registry. The registry contains schema `1`, the exact `mutmut` version, the `lock_sha256` digest, and `exclusions` records with the mutation ID, source/function, original and variant SHA-256 digests, exact diff, supported domain, dependency assumptions, reproduction evidence, reason, reviewer, date, owner approval and an approved disposition. Preserve pending reviews outside the exclusion registry.

## Installed distribution

Use a new directory outside the checkout. uv 0.13.10 checks the lock with `uv lock --check`; its build command takes `--no-sources` and uses an isolated build environment.

```bash
set -euo pipefail
install_check=$(mktemp -d /tmp/eda-installed-XXXXXXXX)
uv lock --check
uv build --no-sources --python 3.12.1 --out-dir "$install_check/distributions"
uv export --locked --no-dev --no-emit-project --format requirements-txt > "$install_check/runtime.txt"
uv venv --python 3.12.1 "$install_check/venv"
uv pip sync --strict --require-hashes --python "$install_check/venv/bin/python" "$install_check/runtime.txt"
uv pip install --no-deps --python "$install_check/venv/bin/python" "$install_check"/distributions/*.whl
uv pip check --python "$install_check/venv/bin/python"
cd "$install_check"
unset PYTHONPATH PYTHONHOME
venv/bin/eda-studio --output report.json
venv/bin/eda-studio-benchmark --cv-splits 2 --tree-estimators 10 --output benchmark.json --report-output report.json
venv/bin/eda-studio --serve --output report.json
```

The two installed commands load the synthetic demo data when `--input` is omitted. The dashboard serves HTML, CSS, JavaScript and report data from the installed package and local output directories. Inspect both archives before distribution. Treat old benchmark files with malformed, incompatible or nonfinite contents as unavailable and rerun the benchmark explicitly when needed.

## Dependency and hosted checks

From the migrated checkout, create a new output directory and audit the locked package inventory across platform markers.

```bash
audit_dir=$(mktemp -d "$PWD/artifacts/sca-XXXXXXXX")
uv lock --check
uv run --locked python scripts/verify.py audit-input "$audit_dir/dependencies.txt"
audit_status=0
uv run --locked pip-audit --require-hashes --disable-pip \
  -r "$audit_dir/dependencies.txt" -f json -o "$audit_dir/sca.json" || audit_status=$?
uv run --locked python scripts/verify.py audit-report "$audit_dir/sca.json"
test "$audit_status" -eq 0
```

Validate hosted proof on the exact published candidate commit. The security workflow validates CodeQL SARIF and ZAP report structure and findings. DAST requires an owner-verified immutable `EDA_STUDIO_ZAP_IMAGE` digest. The published baseline and local snapshot have distinct identities. See the acceptance evidence for any remaining gates.

## Evidence

- Repository: https://github.com/JonatanCordoba/eda-studio/tree/a27c521f5f1c2c45800ca293c43d76fadb880cf0
- Packaging: https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/
- Ruff configuration: https://docs.astral.sh/ruff/configuration/
- Pyright configuration: https://microsoft.github.io/pyright/#/configuration
- Cross-validation API: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_validate.html
- pytest warnings: https://docs.pytest.org/en/8.4.x/how-to/capture-warnings.html
- uv lock and synchronization: https://docs.astral.sh/uv/concepts/projects/sync/
- mutmut 3.3.1 metadata/results implementation: https://github.com/boxed/mutmut/blob/3.3.1/mutmut/__main__.py
- ZAP API scan: https://www.zaproxy.org/docs/docker/api-scan/
- CodeQL analysis: https://github.com/github/codeql-action/tree/74c1aea9df7c0f02e9b7bfe4a8935abf2e5e3aa6
- Published candidate dev tools: https://pypi.org/project/ruff/0.11.13/ ; https://pypi.org/project/pyright/1.1.414/ ; https://pypi.org/project/coverage/7.8.1/ ; https://pypi.org/project/mutmut/3.3.1/ ; https://pypi.org/project/playwright/1.65.2/ ; https://pypi.org/project/pip-audit/2.9.0/


## Static-analysis Patch 03

The approved development-only change pins Pyright 1.1.414, Playwright 1.65.2,
pandas-stubs 2.3.3.260113 and scipy-stubs 1.18.1.1. The scoped scikit-learn
static declarations are documented in `typings/README.md`. Strict Pyright,
Ruff, warning handling and all quality thresholds remain unchanged.

Use the **existing local** `uv.lock` with the guarded refresh, rather than
replacing it with a lock from the original migration archive:

```bash
.venv/bin/python scripts/refresh_dev_lock.py
uv sync --locked --all-extras
uv run --locked ruff check --fix .
uv run --locked ruff format .
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright --warnings
unset EDA_STUDIO_CHROMIUM_EXECUTABLE
uv run --locked playwright install --with-deps chromium
uv run --locked pytest -q -ra
```

The refresh checks the runtime package version/source set and restores the
original lock if resolution or validation fails. This section records the earlier Patch 03 workflow. Use the locked commands above for the current candidate.
