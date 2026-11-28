# EDA Studio

**An explainable, Python-powered toolkit for exploratory data analysis,
feature relationship analysis, and machine learning model selection.**

Choosing a machine learning algorithm should start with understanding
the data---not guessing whether Random Forest, XGBoost, or Logistic
Regression will perform best.

**EDA Studio** helps make that first decision more
systematic. It profiles tabular datasets, analyzes relationships between
features and targets, visualizes distributions, and generates an
explainable shortlist of candidate model families.

The analysis engine is written in Python. A lightweight, mobile-first
HTML dashboard presents the results.

> **This is a model-selection assistant, not an AutoML system.** Its
> recommendations are evidence-based starting points, not guarantees of
> predictive performance. Model training and cross-validation are
> available as a separate, explicitly triggered workflow.

**Author:** Jonatan Cordoba  
**Repository:** [github.com/JonatanCordoba/eda-studio](https://github.com/JonatanCordoba/eda-studio)  
**Version:** v0.1.0  
**License:** MIT

------------------------------------------------------------------------

## Overview

The application separates the model-selection workflow into three
stages:

  -----------------------------------------------------------------------
  Stage                               Purpose
  ----------------------------------- -----------------------------------
  **1. Dataset Overview**             Understand the dataset's structure,
                                      quality, types, missing values, and
                                      target distribution.

  **2. Distributions &                Explore feature distributions,
  Relationships**                     feature--target associations, and
                                      feature redundancy.

  **3. Model Recommendations**        Translate the observed data
                                      characteristics into candidate
                                      algorithms, preprocessing
                                      strategies, and validation
                                      considerations.
  -----------------------------------------------------------------------

The dashboard does not calculate statistical metrics in the browser.
Python generates the diagnostics and JSON report; HTML is responsible
for presenting them.

## Features

### 1. Dataset Overview

A comprehensive profile of the original dataset, including:

-   Dataset dimensions, memory footprint, target, and task metadata.
-   Column-level data types and semantic roles.
-   Non-null counts, missing values, missingness rates, unique values,
    and memory usage.
-   Original `head(5)` preview.
-   Descriptive statistics for numerical and categorical columns.
-   Duplicate-row detection.
-   Constant and all-missing column detection.
-   High-cardinality and identifier-like field indicators.
-   Target distribution and the number of rows available for
    target-dependent analysis.

The original dataset remains available for inspection. Excluding a
column from model-selection diagnostics does not remove it from the EDA
report.

### 2. Distributions & Feature Relationships

Explore individual feature behavior and relationships between variables
through named charts, statistical summaries, association tables, and
heatmaps.

**Distribution analysis**

For numerical features and regression targets:

-   Histograms and quartiles.
-   Interquartile range (IQR).
-   IQR-fence outlier counts.
-   Mean and standard deviation.
-   Skewness and kurtosis.

For categorical features and classification targets:

-   Category frequency charts.
-   Category counts and cardinality.
-   Support for integer-coded columns explicitly configured as
    categorical.

**Feature--target relationships**

-   Association metrics selected according to variable types.
-   Mutual information ranking.
-   Identification of the strongest univariate signals.

**Feature--feature relationships**

-   Pairwise association analysis.
-   Ranked association heatmap.
-   Configurable redundancy flags.
-   Identification of potentially related or redundant predictors.

Supported statistical methods:

  -----------------------------------------------------------------------
  Variable types          Metric                  What it measures
  ----------------------- ----------------------- -----------------------
  Numeric ↔ Numeric       Pearson's *r*           Linear association

  Numeric ↔ Numeric       Spearman's *ρ*          Monotonic rank
                                                  association

  Categorical ↔ Numeric   Correlation ratio (Eta) Association between
                                                  category groups and
                                                  numerical variation

  Categorical ↔           Bias-corrected Cramér's Symmetric nominal
  Categorical             V                       association

  Categorical ↔           Theil's U               Directional uncertainty
  Categorical                                     reduction

  Feature ↔ Target        Mutual Information      Statistical dependence,
                                                  measured in nats
  -----------------------------------------------------------------------

### 3. Model Recommendations

The recommendation engine translates dataset characteristics and
statistical diagnostics into an explainable model-family shortlist.

Recommendations consider:

-   Problem type: classification or regression.
-   Sample size and dimensionality.
-   Numerical versus categorical feature composition.
-   Categorical cardinality.
-   Missingness.
-   Feature--target association patterns.
-   Feature redundancy and other data-quality signals.

The dashboard also provides:

-   Candidate model families.
-   Encoding and preprocessing considerations.
-   Strongest observed feature signals.
-   Feature pairs worth reviewing.
-   Validation caveats and suggested next steps.

**Recommendations do not trigger model training, cross-validation, or
hyperparameter tuning.**

When matching benchmark results already exist, the dashboard can display
them alongside the recommendations. Results are only displayed when the
dataset signature, target, task, categorical overrides, and
excluded-feature configuration match.

Without matching empirical results, the dashboard makes that limitation
explicit rather than presenting a statistical recommendation as a proven
winner.

------------------------------------------------------------------------

## Quick Start

### Requirements

-   Linux, macOS, or WSL with Bash.
-   Internet access for the initial UV, Python, and dependency
    installation.
-   Python **3.12.1**.
-   [UV](https://docs.astral.sh/uv/) for Python and dependency
    management. The setup script can install UV if necessary.

### Installation

Clone the repository and enter its directory:

``` bash
git clone https://github.com/JonatanCordoba/eda-studio.git
cd eda-studio
```

Run the setup script:

``` bash
source ./setup.sh
```

This automates:

1.  UV installation, if needed.
2.  CPython 3.12.1 installation and pinning.
3.  Dependency installation.
4.  Virtual environment activation.
5.  Test execution.

**Important:** Source the script rather than executing it as a child
process. This allows it to activate `.venv` in your current terminal.

### Launch the dashboard

``` bash
uv run python run_analysis.py --serve --open-browser
```

Open the dashboard at:

``` text
http://127.0.0.1:8765
```

Stop the local server with `Ctrl+C`.

By default, the application uses:

-   Dataset: `data/dataset_test.csv`
-   Target: `churn`
-   Task: `classification`

The dashboard also supports uploading a different CSV, selecting its target,
running Python diagnostics, and explicitly launching baseline cross-validation
with the **Benchmark** button. Benchmark results are displayed in Tab 3.

------------------------------------------------------------------------

## Working with Your Own Dataset

### Command-line analysis

Classification example:

``` bash
uv run python run_analysis.py \
  --input data/my_dataset.csv \
  --target churned \
  --task classification \
  --categorical postal_code region_code \
  --exclude internal_id outcome_timestamp \
  --serve --open-browser
```

Regression example:

``` bash
uv run python run_analysis.py \
  --input data/housing.csv \
  --target sale_price \
  --task regression \
  --serve --open-browser
```

**Categorical overrides**

Use `--categorical` when a column is stored as a number but represents
categories, such as postal codes, region codes, or product identifiers.

**Excluded features**

Use `--exclude` for fields that should not participate in feature
association analysis or model recommendations, such as:

-   Internal identifiers.
-   Post-outcome fields.
-   Data leakage candidates.
-   Columns unavailable at prediction time.

Excluded fields remain visible in the dataset overview and EDA. They are
removed from feature relationship diagnostics, recommendations, and
benchmark predictors.

The target is never included as a predictor.

### Upload through the dashboard

1.  Start the application.
2.  Enter the target column name.
3.  Select classification or regression.
4.  Upload the CSV using **Dataset CSV**.
5.  Optionally specify categorical overrides and excluded columns.
6.  Select **Run Python diagnostics**.
7.  Select **Benchmark** to explicitly launch baseline cross-validation.

The browser sends the CSV to the local Python process. Python generates
a new report, which the dashboard then renders. The Benchmark action invokes
`run_benchmarks.py` with the active project interpreter, using the selected
target, task, categorical overrides, and excluded features. The uploaded CSV
is held in a temporary file that is removed after the command finishes.
Benchmark results are then attached to the refreshed report and displayed in
Tab 3. Opening the recommendation tab alone never starts model fitting or CV.

**Privacy considerations:** CSV processing happens locally; files are
not sent to a third-party service. Reports include source-row previews
and dataset summaries, so treat `reports/latest/` as potentially
sensitive. The server binds to `127.0.0.1` by default. Do not expose it
to an untrusted network without implementing authentication and
transport security.

------------------------------------------------------------------------

## Python Workflows

The project separates descriptive diagnostics from empirical model
evaluation.

### 1. Generate diagnostics and a report

This workflow does not train predictive models.

``` bash
uv run python run_analysis.py \
  --input data/dataset_test.csv \
  --target churn \
  --task classification
```

The generated report is saved to:

``` text
reports/latest/report.json
```

Add `--serve --open-browser` to launch the dashboard after report
generation.

The analysis pipeline uses Python, pandas, NumPy, SciPy, and
scikit-learn's mutual-information estimators.

**Reusable Python API**

``` python
import pandas as pd

from reporting import build_analysis_report, write_report

frame = pd.read_csv("data/dataset_test.csv")

report = build_analysis_report(
    frame,
    target="churn",
    task_type="classification",
    categorical_features=["region_code"],
    source_name="my_dataset.csv",
)

write_report(report, "reports/latest/report.json")
```

### 2. Run optional baseline benchmarks

Benchmarking is a separate, explicit experiment. It fits predefined
baseline models and evaluates them using cross-validation.

Classification:

``` bash
uv run python run_benchmarks.py \
  --input data/dataset_test.csv \
  --target churn \
  --task classification \
  --cv-splits 5
```

Regression:

``` bash
uv run python run_benchmarks.py \
  --input data/dataset_test.csv \
  --target revenue \
  --task regression \
  --cv-splits 5
```

Group-aware validation:

``` bash
uv run python run_benchmarks.py \
  --input data/events.csv \
  --target converted \
  --task classification \
  --group-column customer_id \
  --exclude post_event_field \
  --cv-splits 5
```

The benchmark runner:

-   Saves results to `reports/latest/benchmark.json`.
-   Refreshes `reports/latest/report.json`.
-   Uses identical materialized folds for all candidate models.
-   Fits imputation, scaling, and encoding within each training fold
    using scikit-learn pipelines.
-   Supports GroupKFold through `--group-column`.
-   Accepts custom scikit-learn splitters through the Python API.

The dashboard's top-level **Benchmark** button can explicitly invoke this
runner for the currently uploaded dataset. The recommendation tab itself only
displays matching results and never starts an experiment when opened.

Results are only considered valid for the matching dataset signature,
target, task, categorical overrides, and excluded-feature configuration.

### Baseline candidates

  -----------------------------------------------------------------------
  Task                                Models
  ----------------------------------- -----------------------------------
  Classification                      DummyClassifier,
                                      LogisticRegression,
                                      RandomForestClassifier,
                                      ExtraTreesClassifier,
                                      HistGradientBoostingClassifier

  Regression                          DummyRegressor, Ridge,
                                      RandomForestRegressor,
                                      ExtraTreesRegressor,
                                      HistGradientBoostingRegressor
  -----------------------------------------------------------------------

**Classification metrics**

-   Balanced accuracy.
-   Macro-F1.
-   ROC-AUC and average precision for binary classification.

**Regression metrics**

-   R².
-   Mean Absolute Error (MAE).
-   Root Mean Squared Error (RMSE).

Training-fold versus held-out-fold metrics are reported to help identify
possible generalization gaps. These gaps are diagnostic signals, not
universal overfitting thresholds.

These are fixed baseline comparisons---not hyperparameter searches. For
time-dependent or otherwise structured data, choose a validation
strategy that reflects the actual prediction scenario.

------------------------------------------------------------------------

## Statistical Methods: Interpretation and Limitations

Statistical association is useful for understanding data, but it should
not be confused with predictive performance.

Keep the following limitations in mind:

-   **Mutual information** measures estimated statistical dependence. It
    does not prove a particular nonlinear relationship or establish
    predictive value.
-   **Spearman's correlation** measures monotonic relationships. It does
    not reliably identify arbitrary nonlinear patterns, such as U-shaped
    relationships.
-   **Cramér's V** is symmetric. It does not establish a directional
    predictive relationship.
-   **Theil's U** is directional, but its interpretation depends on
    which variable is used to explain the other.
-   **Pairwise association** does not establish causality or mean that a
    feature should automatically be removed.
-   **Univariate metrics** can miss interaction-only signals that become
    useful when features are considered together.
-   **High-cardinality identifiers** can appear strongly associated on
    small samples. Their semantics and leakage risk should be
    investigated.
-   **Feature redundancy** is a reason to investigate, not an automatic
    instruction to drop a variable.

The pairwise association scan has **O(p²)** complexity, where *p* is the
number of analyzed features. The Python engine limits pairwise analysis
to 100 features by default and records when the scan is truncated.

Feature--target statistics use the target variable. If those statistics
inform feature selection or transformations, perform the selection
within each training fold, or preserve an untouched test set for final
evaluation.

**The final model should be selected using an appropriate validation
strategy and metrics aligned with the business problem---not correlation
scores alone.**

------------------------------------------------------------------------

## Architecture

The project keeps computation, recommendations, benchmarking, and
presentation separate.

``` text
.
├── index.html
├── eda_studio.py
├── reporting.py
├── recommendations.py
├── app_server.py
├── run_analysis.py
├── run_benchmarks.py
├── eda-studio.py
├── data/
│   └── dataset_test.csv
├── reports/
│   └── demo_report.json
├── tests/
│   ├── test_eda_studio.py
│   ├── test_reporting.py
│   └── test_web_app.py
├── .github/
│   └── workflows/
│       └── ci.yml
├── .python-version
├── .gitignore
├── setup.sh
├── pyproject.toml
├── LICENSE
└── README.md
```

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  `eda_studio.py`                Statistical association helpers and
                                      optional scikit-learn CV API

  `reporting.py`                      EDA profiling, distributions, and
                                      JSON report generation

  `recommendations.py`                Explainable model-family
                                      recommendations; no model fitting

  `run_analysis.py`                   Run diagnostics and optionally
                                      launch the dashboard

  `run_benchmarks.py`                 Explicit baseline model training
                                      and cross-validation

  `eda-studio.py`                     Convenience entry point for the
                                      diagnostics dashboard

  `app_server.py`                     Local HTTP server with CSV analysis
                                      and explicit benchmark endpoints

  `index.html`                        Mobile-first dark dashboard for
                                      report visualization

  `tests/`                            Automated tests for diagnostics,
                                      reporting, and web application
                                      behavior
  -----------------------------------------------------------------------

Python is the source of truth for all statistical calculations. The HTML
dashboard consumes the generated JSON report.

Generated reports and benchmark artifacts are stored under
`reports/latest/` and ignored by Git. `reports/demo_report.json` is a
sample report generated from the included synthetic dataset.

------------------------------------------------------------------------

## Environment and Dependencies

The project uses:

-   **Python:** 3.12.1, pinned in `.python-version` and
    `pyproject.toml`.
-   **UV:** Python interpreter and dependency management.
-   **pytest:** Automated testing.
-   **ipykernel:** Support for interactive Python environments and
    editor-integrated kernels.

All dependencies are managed through `pyproject.toml`. There is no
separate `requirements.txt`.

  -----------------------------------------------------------------------
  Dependency                          Purpose
  ----------------------------------- -----------------------------------
  NumPy                               Numerical operations and arrays

  pandas                              CSV loading, profiling, and report
                                      tables

  SciPy                               Statistical association
                                      calculations

  scikit-learn                        Mutual information, preprocessing
                                      pipelines, and optional CV
                                      baselines

  ipykernel                           Interactive Python kernel support

  pytest                              Automated tests (development extra)
  -----------------------------------------------------------------------

### Manual installation

If UV is already installed:

``` bash
uv python install 3.12.1
uv python pin 3.12.1
uv sync --all-extras
uv run pytest -q
```

Alternatively, use the `setup.sh` script described in Quick Start.

------------------------------------------------------------------------

## Testing and Validation

Run the test suite:

``` bash
uv run pytest -q
```

Compile the Python modules:

``` bash
uv run python -m compileall -q \
  eda_studio.py \
  reporting.py \
  recommendations.py \
  app_server.py \
  run_analysis.py \
  run_benchmarks.py
```

Validate the setup script:

``` bash
bash -n setup.sh
```

------------------------------------------------------------------------

## Contributing

Contributions are welcome.

When extending the project:

-   Keep descriptive diagnostics separate from empirical model
    evaluation.
-   Keep recommendation logic explainable and avoid presenting
    heuristics as guarantees.
-   Add tests for changes to statistical methods, report generation, and
    dashboard behavior.
-   Preserve mobile responsiveness and meaningful chart labels.
-   Avoid data leakage in preprocessing and validation workflows.
-   Update this README whenever metrics, commands, report schemas, or
    dashboard behavior change.

------------------------------------------------------------------------

## License

EDA Studio is released under the MIT License. See [LICENSE](LICENSE) for the full terms.
