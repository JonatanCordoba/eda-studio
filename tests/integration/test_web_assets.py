"""Regression tests for web assets."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "src" / "eda_studio" / "web"


def test_html_has_three_tabs_mobile_first_and_named_charts() -> None:
    """Check html has three tabs mobile first and named charts."""
    html = (
        (WEB / "index.html").read_text(encoding="utf-8")
        + (WEB / "styles.css").read_text(encoding="utf-8")
        + (WEB / "app.js").read_text(encoding="utf-8")
    )
    assert 'data-tab="overview"' in html
    assert 'data-tab="explore"' in html
    assert 'data-tab="recommend"' in html
    assert "head(5)" in html
    assert 'id="excludeInput"' in html
    assert "excluded_features" in html
    assert "Feature\u2013target mutual information ranking" in html
    assert "Feature association heatmap" in html
    assert "This tab does not fit models" in html
    assert "@media(min-width:640px)" in html
    assert "@media(min-width:1024px)" in html
    assert "fetch('/api/analyze'" in html
    assert "fetch('/api/benchmark'" in html
    assert "function inferTargetTask" in html
    assert "taskWasManuallySet" in html
    assert "uniqueShare>0.5" in html


def test_inline_javascript_passes_node_syntax_check(tmp_path: Path) -> None:
    """Check inline javascript passes node syntax check."""
    scripts = [(WEB / "app.js").read_text(encoding="utf-8")]
    assert scripts[0], "No application script was found."
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is optional locally; CI installs it for this check.")
    script_path = tmp_path / "app.js"
    script_path.write_text("\n".join(scripts), encoding="utf-8")
    # Node is resolved with shutil.which and executes only our test fixture.
    subprocess.run([node, "--check", str(script_path)], check=True, capture_output=True, text=True)  # noqa: S603


def test_target_task_inference_suggests_regression_for_high_cardinality_numeric_target(
    tmp_path: Path,
) -> None:
    """Check target task inference suggests regression for high cardinality numeric target."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is optional locally; CI installs it for this check.")
    html = (
        (WEB / "index.html").read_text(encoding="utf-8")
        + (WEB / "styles.css").read_text(encoding="utf-8")
        + (WEB / "app.js").read_text(encoding="utf-8")
    )
    start = html.index("function inferTargetTask(")
    end = html.index("\nfunction populateTargetOptions", start)
    helper = html[start:end]
    script = tmp_path / "task-inference.js"
    script.write_text(
        helper
        + "\nconst infer = inferTargetTask;\n"
        + "const regression = infer('feature,target\\n1,0.1\\n2,0.2\\n3,0.3\\n4,0.4\\n', 1);\n"
        + "const classification = infer('feature,target\\n1,0\\n2,1\\n3,0\\n4,1\\n', 1);\n"
        + "if (regression.suggestedTask !== 'regression' || classification.suggestedTask !== 'classification') process.exit(1);\n",
        encoding="utf-8",
    )
    # The script is generated locally from packaged application assets.
    subprocess.run([node, str(script)], check=True, capture_output=True, text=True)  # noqa: S603


def test_repository_metadata_is_synced_and_obsolete_artifacts_are_removed() -> None:
    """Check repository metadata is synced and obsolete artifacts are removed."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    python_pin = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert python_pin == "3.12.1"
    assert 'requires-python = "==3.12.1"' in pyproject
    assert '"ipykernel' in pyproject
    assert (ROOT / "setup.sh").is_file()
    assert not (ROOT / "requirements.txt").exists()
    assert not (ROOT / "FACT_CHECK.md").exists()
    assert not (ROOT / "notebooks").exists()


def test_dashboard_points_to_installed_migration_commands() -> None:
    """Keep the dashboard recovery guidance usable outside the checkout."""
    script = (ROOT / "src" / "eda_studio" / "web" / "app.js").read_text(encoding="utf-8")
    assert "eda-studio --serve" in script
    assert "eda-studio-benchmark" in script
    assert "run_analysis.py" not in script
    assert "run_benchmarks.py" not in script
