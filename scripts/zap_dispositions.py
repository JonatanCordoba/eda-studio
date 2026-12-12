"""Match owner-approved informational cache observations in stage-specific ZAP evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, cast

from verify_support import fingerprint, load_json, require_object

INSTANCE_FIELDS = ("uri", "method", "param", "evidence")


def _instance_hash(rule: object, instance: dict[str, object]) -> str:
    """Hash the reviewed rule and exact method, URI, parameter and evidence tuple."""
    values = {field: instance.get(field) for field in INSTANCE_FIELDS}
    if not isinstance(rule, str) or any(not isinstance(value, str) for value in values.values()):
        raise ValueError("Incomplete ZAP instance identity")
    body = json.dumps({"rule": rule, **values}, sort_keys=True, separators=(",", ":"))
    return fingerprint(body.encode("utf-8"))


def approved_passive_instances(
    version: str, image: str, alerts: list[object], registry: Path
) -> list[tuple[str, str]]:
    """Verify every passive instance and return the exact matched approvals for the log."""
    return approved_instances(version, image, alerts, registry, stage="passive")


def approved_instances(
    version: str,
    image: str,
    alerts: list[object],
    registry: Path,
    *,
    stage: Literal["active", "passive"],
) -> list[tuple[str, str]]:
    """Bind each no-store observation to an approval for this exact evidence stage."""
    data = load_json(registry)
    decisions = data.get("instances")
    if (
        data.get("schema") != 1
        or data.get("stage") != stage
        or data.get("image") != image
        or data.get("version") != version
        or not isinstance(decisions, list)
        or not decisions
    ):
        raise ValueError(
            f"{stage.capitalize()} ZAP disposition registry or scanner identity differs"
        )
    approved: dict[str, str] = {}
    for raw in cast(list[object], decisions):
        entry = require_object(raw)
        digest = _instance_hash(entry.get("rule"), require_object(entry.get("instance")))
        approval = entry.get("approval_id")
        if (
            entry.get("state") != "owner-approved"
            or not isinstance(approval, str)
            or not approval
            or entry.get("sha256") != digest
            or digest in approved
        ):
            raise ValueError(f"Invalid or duplicate {stage} ZAP approval")
        approved[digest] = approval

    matched: dict[str, str] = {}
    for value in alerts:
        alert = require_object(value)
        instances = alert.get("instances")
        if (
            alert.get("alertRef") != "10049-1"
            or alert.get("pluginid") != "10049"
            or alert.get("riskcode") != "0"
            or alert.get("riskdesc") != "Informational (Medium)"
            or alert.get("confidence") != "2"
            or alert.get("systemic") is not False
            or not isinstance(instances, list)
            or not instances
            or alert.get("count") != str(len(cast(list[object], instances)))
        ):
            raise ValueError(f"Unresolved {stage} ZAP alert")
        for raw in cast(list[object], instances):
            instance = require_object(raw)
            digest = _instance_hash(alert["alertRef"], instance)
            if (
                instance.get("attack") != ""
                or instance.get("otherinfo") != ""
                or digest not in approved
                or digest in matched
            ):
                raise ValueError(f"Unresolved or duplicate {stage} ZAP instance: {digest}")
            matched[digest] = approved[digest]
    return [(approval, digest) for digest, approval in matched.items()]
