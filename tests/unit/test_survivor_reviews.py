"""Exercise exact residual decisions independently of scores and exclusions."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from mutation_dispositions import approved_exclusions, variant_evidence
from mutation_evidence import Mutation
from mutation_gate import check_scores
from mutation_proofs import maintained_inputs, proof_digest
from mutation_reviews import REGISTRY, proof_context, reviewed_survivors
from verify_support import file_hash

M = Mutation(
    "src/eda_studio/example.py",
    "label",
    "def label(): return 'x'\n",
    "def label(): return 'X'\n",
    0,
)


@pytest.fixture
def review(tmp_path: Path) -> dict[str, object]:
    """Bind an explicitly synthetic formatting decision to a small maintained tree."""
    source = tmp_path / M.source
    source.parent.mkdir(parents=True)
    source.write_text(M.original)
    (tmp_path / "uv.lock").write_text("locked")
    (tmp_path / REGISTRY).parent.mkdir()
    return {
        **proof_context(tmp_path),
        **variant_evidence(M),
        "mutation": "a",
        "source_sha256": file_hash(source),
        "decision": "owner-accepted-residual-risk",
        "risk": "P2",
        "violates_critical_invariant": False,
        "date": "2026-12-07",
        "supported_domain": "Synthetic CLI",
        "observed_difference": "Uppercase label",
        "contract": "Display only",
        "justification": "Same values",
        "reproduction": "Call label()",
        "consequences": "Different case",
        "follow_up": "Review display changes",
        "reviewer": "Fixture owner",
        "owner_approval": "Synthetic decision 1",
        "revalidation": "On changes to label consumers",
    }


def save(root: Path, *rows: dict[str, object]) -> None:
    """Write only the temporary review registry."""
    (root / REGISTRY).write_text(
        json.dumps({"schema": 2, "reviews": rows, "reviews_sha256": proof_digest(rows)})
    )


def test_counted_review(
    tmp_path: Path, review: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    """At exactly 95%, count the survivor twice across scopes and keep future kills."""
    save(tmp_path, review)
    outcomes = {str(i): replace(M, exit_code=1) for i in range(19)} | {"a": M}
    allowed = frozenset(reviewed_survivors(tmp_path, outcomes, set()))
    assert allowed == {"a"}
    check_scores(outcomes, set(outcomes), {}, tmp_path)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    for line in lines:
        report = json.loads(line.split(" ", 1)[1])
        assert (
            report["denominator"],
            report["killed"],
            report["survived"],
            report["accepted_survivors"],
        ) == (20, 19, 1, ["a"])
    with pytest.raises(ValueError, match="18/19"):
        check_scores(outcomes, set(outcomes) - {"1"}, {}, tmp_path)
    with pytest.raises(ValueError, match="overall: 8/9"):
        check_scores(
            {k: v for k, v in outcomes.items() if k == "a" or int(k) < 8}, {"1"}, {}, tmp_path
        )
    outcomes["a"] = replace(M, exit_code=1)
    assert reviewed_survivors(tmp_path, outcomes, set()) == set()
    check_scores(outcomes, set(outcomes), {}, tmp_path)
    assert '"killed": 20' in capsys.readouterr().out
    outcomes["b"] = M
    with pytest.raises(ValueError, match="1 survivors require"):
        check_scores(outcomes, set(outcomes), {}, tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("risk", "P0"),
        ("violates_critical_invariant", True),
        ("decision", "proposed"),
        ("owner_approval", "pending"),
        ("reviewer", " "),
        ("date", "bad"),
        ("mutation", "*"),
        ("source_sha256", "bad"),
        ("original_sha256", "bad"),
        ("variant_sha256", "bad"),
        ("diff", "other"),
        ("python", "3.12.2"),
        ("mutmut", "other"),
        ("lock_sha256", "bad"),
        ("dependencies_sha256", "bad"),
        ("extra", True),
    ],
)
def test_bad_review(tmp_path: Path, review: dict[str, object], key: str, value: object) -> None:
    """Never apply an ambiguous, stale or critical decision, even above both thresholds."""
    save(tmp_path, review | {key: value})
    with pytest.raises(ValueError):
        reviewed_survivors(tmp_path, {"a": M}, set())


def test_fail_closed(tmp_path: Path, review: dict[str, object]) -> None:
    """Reject duplicate, missing, unresolved, changed dependency and incomplete evidence."""
    with pytest.raises(FileNotFoundError):
        reviewed_survivors(tmp_path, {"a": M}, set())
    save(tmp_path, review, review)
    with pytest.raises(ValueError, match="duplicate"):
        reviewed_survivors(tmp_path, {"a": M}, set())
    save(tmp_path, review)
    with pytest.raises(ValueError, match="Unresolved"):
        reviewed_survivors(tmp_path, {"a": replace(M, exit_code=-24)}, set())
    (tmp_path / "README.md").write_text("Changed supported contract")
    with pytest.raises(ValueError, match="Stale"):
        reviewed_survivors(tmp_path, {"a": M}, set())
    review.pop("owner_approval")
    (tmp_path / "README.md").unlink()
    save(tmp_path, review)
    with pytest.raises(ValueError):
        reviewed_survivors(tmp_path, {"a": M}, set())
    (tmp_path / REGISTRY).write_text('{"schema":true,"reviews":[]}')
    with pytest.raises(ValueError):
        reviewed_survivors(tmp_path, {"a": M}, set())


@pytest.mark.parametrize("code", [0, 1])
def test_conflicting_history(tmp_path: Path, review: dict[str, object], code: int) -> None:
    """Reject dual decisions even when a later kill disables the exclusion."""
    save(tmp_path, review)
    outcomes = {"a": replace(M, exit_code=code)}
    path = tmp_path / "dispositions.json"
    dependencies = {"repo/" + M.source: file_hash(tmp_path / M.source)}
    entry = review | {
        "proof_dependency_fingerprints": dependencies,
        "state": "owner-approved",
        "disposition": "equivalent",
        "reason": "Fixture",
        "dependencies": "Fixture",
    }
    path.write_text(
        json.dumps(
            {
                "schema": 2,
                "mutmut": "3.3.1",
                "python": "3.12.1",
                "lock_sha256": review["lock_sha256"],
                "maintained_sha256": proof_digest(maintained_inputs(tmp_path)),
                "proof_inputs": dependencies,
                "proof_sha256": proof_digest([dependencies, [entry]]),
                "exclusions": [entry],
            }
        )
    )
    registered: set[str] = set()
    approved_exclusions(path, outcomes, str(review["lock_sha256"]), tmp_path, registered=registered)
    with pytest.raises(ValueError, match="conflicting"):
        reviewed_survivors(tmp_path, outcomes, registered)


def test_missing_review_row(tmp_path: Path, review: dict[str, object]) -> None:
    """A removed row invalidates the inventory even if its former mutant is killed."""
    save(tmp_path, review)
    path = tmp_path / REGISTRY
    data = json.loads(path.read_bytes())
    data["reviews"] = []
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="registry"):
        reviewed_survivors(tmp_path, {"a": replace(M, exit_code=1)}, set())
