"""Record pytest call outcomes and distinguish harness failures in mutation workers."""

from __future__ import annotations

import os
from collections.abc import Generator
from importlib import import_module
from pathlib import Path
from typing import cast

import pytest
from mutation_evidence import MUTANT_ID
from verify_support import write_json

Outcome = tuple[str, str, str]
OUTCOMES = pytest.StashKey[list[Outcome]]()
ELAPSED = pytest.StashKey[float]()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Record actual reported outcomes after pytest applies skip and xfail policy."""
    report = yield
    if os.environ.get("MUTANT_UNDER_TEST") == "stats":
        elapsed = item.stash.get(ELAPSED, 0.0) + report.duration
        item.stash[ELAPSED] = elapsed
        # Mutmut 3.3.1 records each phase under the same key, leaving only teardown.
        # Keep its own timeout multipliers and use the measured total test duration.
        durations = cast(dict[str, float], import_module("mutmut").duration_by_test)
        durations[item.nodeid] = elapsed
    if report.failed or (report.when == "call" and report.passed):
        item.session.stash.setdefault(OUTCOMES, []).append(
            (item.nodeid, report.when, report.outcome)
        )
    return report


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Reject setup/teardown errors and zero executed test calls for each active variant."""
    name = os.environ.get("MUTANT_UNDER_TEST", "")
    if MUTANT_ID.fullmatch(name) is None:
        return
    default: list[Outcome] = []
    outcomes = session.stash.get(OUTCOMES, default)
    harness_error = any(phase != "call" for _, phase, _ in outcomes)
    if harness_error:
        session.exitstatus = pytest.ExitCode.INTERNAL_ERROR
    elif exitstatus == pytest.ExitCode.OK and not outcomes:
        session.exitstatus = pytest.ExitCode.NO_TESTS_COLLECTED

    directory = Path(os.environ["EDA_MUTATION_WITNESSES"])
    write_json(
        directory / f"{name}.json",
        {"mutation": name, "exit_code": int(session.exitstatus), "outcomes": outcomes},
    )
