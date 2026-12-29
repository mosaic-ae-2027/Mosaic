#!/usr/bin/env python3
"""Compile and load a typed CMM recovery envelope from probe evidence.

The GPU probe is immutable raw evidence.  This module derives the small
artifact consumed by later, non-actuating exact decision epochs and binds it
to both the raw-result hash and the frozen probe contract.  It intentionally
does not accept point estimates: the allocator receives only the declared
finite-sample interval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from cmm.recovery import RecoveryTimeEnvelope


SCHEMA = "ame.exact-v2-recovery-envelope-artifact.v1"


class RecoveryEnvelopeArtifactError(ValueError):
    pass


def _canonical_digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(name: str, value: Any, *, positive: bool = False) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RecoveryEnvelopeArtifactError(f"{name} must be numeric") from exc
    if not math.isfinite(parsed) or (positive and parsed <= 0.0):
        raise RecoveryEnvelopeArtifactError(
            f"{name} must be finite" + (" and positive" if positive else "")
        )
    return parsed


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _envelope_from_mapping(value: Mapping[str, Any]) -> RecoveryTimeEnvelope:
    if value.get("schema_version") != "ame.recovery-time-envelope.v1":
        raise RecoveryEnvelopeArtifactError("unexpected recovery envelope schema")
    return RecoveryTimeEnvelope(
        component_id=str(value.get("component_id") or ""),
        recovery_class=str(value.get("recovery_class") or ""),
        extent_unit=str(value.get("extent_unit") or ""),
        calibration_digest=str(value.get("calibration_digest") or ""),
        minimum_extent=int(value.get("minimum_extent") or 0),
        maximum_extent=int(value.get("maximum_extent") or 0),
        fixed_lower_seconds=_finite(
            "fixed_lower_seconds", value.get("fixed_lower_seconds")
        ),
        fixed_upper_seconds=_finite(
            "fixed_upper_seconds", value.get("fixed_upper_seconds")
        ),
        per_extent_lower_seconds=_finite(
            "per_extent_lower_seconds", value.get("per_extent_lower_seconds")
        ),
        per_extent_upper_seconds=_finite(
            "per_extent_upper_seconds", value.get("per_extent_upper_seconds")
        ),
        calibration_horizon_seconds=_finite(
            "calibration_horizon_seconds",
            value.get("calibration_horizon_seconds"),
            positive=True,
        ),
        below_minimum_policy=str(
            value.get("below_minimum_policy") or "CALIBRATION_MISSING"
        ),
        above_maximum_policy=str(
            value.get("above_maximum_policy") or "CALIBRATION_MISSING"
        ),
    )


def compile_recovery_envelope_artifact(source_path: Path) -> Mapping[str, Any]:
    source = source_path.resolve()
    try:
        result = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecoveryEnvelopeArtifactError("cannot read recovery result") from exc
    if (
        result.get("schema_version") != "ame.exact-v2-recovery-probe-result.v1"
        or result.get("valid") is not True
        or result.get("completed") is not True
        or result.get("stopping_rule_terminal")
        != "FOUR_MATCHED_PAIRS_COMPLETE_NO_AUTOMATIC_REFINEMENT"
        or result.get("gmm_policy_action_issued") is not False
        or int(result.get("global_budget_curve_points") or 0) != 0
        or result.get("gpu_cleanup_matches_preflight") is not True
    ):
        raise RecoveryEnvelopeArtifactError(
            "recovery result did not reach the frozen valid terminal"
        )
    calibration = result.get("round0_calibration") or {}
    if calibration.get("schema_version") != "ame.recovery-mean-calibration.v2":
        raise RecoveryEnvelopeArtifactError("round0 calibration is missing")
    anchors = list(calibration.get("anchors") or ())
    support = list(calibration.get("extent_support") or ())
    if len(anchors) != 2 or len(support) != 2:
        raise RecoveryEnvelopeArtifactError("calibration must have two anchors")
    pair_rows = list(result.get("pair_results") or ())
    probes = [row.get("matched_probe") or {} for row in pair_rows]
    pair_ids = [str(item.get("pair_id") or "") for item in probes]
    if (
        len(probes) != 4
        or len(set(pair_ids)) != 4
        or int(calibration.get("sample_count") or 0) != 4
        or sum(int(item.get("sample_count") or 0) for item in anchors) != 4
    ):
        raise RecoveryEnvelopeArtifactError("matched-pair evidence is incomplete")
    key = (
        str(calibration.get("component_id") or ""),
        str(calibration.get("recovery_class") or ""),
        str(calibration.get("extent_unit") or ""),
    )
    if any(
        (
            str(item.get("component_id") or ""),
            str(item.get("recovery_class") or ""),
            str(item.get("extent_unit") or ""),
        )
        != key
        for item in probes
    ):
        raise RecoveryEnvelopeArtifactError("probe and calibration keys disagree")
    extent_values = sorted({int(item.get("extent_value") or 0) for item in probes})
    if extent_values != [int(support[0]), int(support[1])]:
        raise RecoveryEnvelopeArtifactError("probe support disagrees with calibration")
    horizon = _finite(
        "recovery_horizon_seconds",
        calibration.get("recovery_horizon_seconds"),
        positive=True,
    )
    intervals = []
    for anchor in anchors:
        interval = list(anchor.get("mean_recovery_seconds_interval") or ())
        if len(interval) != 2:
            raise RecoveryEnvelopeArtifactError("anchor interval is incomplete")
        lower = _finite("anchor lower", interval[0])
        upper = _finite("anchor upper", interval[1])
        if lower < 0.0 or lower > upper or upper > horizon:
            raise RecoveryEnvelopeArtifactError("anchor interval is invalid")
        intervals.append((lower, upper))
    provenance = {
        "source_probe_result_sha256": _sha256(source),
        "round0_calibration": calibration,
        "matched_probes": sorted(probes, key=lambda item: str(item["pair_id"])),
    }
    envelope = RecoveryTimeEnvelope(
        component_id=key[0],
        recovery_class=key[1],
        extent_unit=key[2],
        calibration_digest=_canonical_digest(provenance),
        minimum_extent=int(support[0]),
        maximum_extent=int(support[1]),
        fixed_lower_seconds=min(item[0] for item in intervals),
        fixed_upper_seconds=max(item[1] for item in intervals),
        per_extent_lower_seconds=0.0,
        per_extent_upper_seconds=0.0,
        calibration_horizon_seconds=horizon,
        below_minimum_policy=(
            "MONOTONE_UPPER_CLAMP_TO_MINIMUM_ZERO_LOWER"
        ),
        above_maximum_policy="FINITE_HORIZON_UNIVERSAL_BOUNDS",
    )
    contract = result.get("contract") or {}
    body = {
        "schema_version": SCHEMA,
        "source_probe_result": {
            "path": str(source),
            "sha256": _sha256(source),
            "run_id": result.get("run_id"),
            "method_source_manifest_digest": (
                (result.get("method_source_manifest") or {}).get("manifest_digest")
            ),
        },
        "source_probe_contract": {
            "path": contract.get("path"),
            "sha256": contract.get("sha256"),
            "contract_digest": contract.get("contract_digest"),
        },
        "confidence_calibration": calibration,
        "recovery_time_envelopes": [envelope.to_mapping()],
        "runtime_uses_point_estimate": False,
        "global_budget_curve_points": 0,
        "uses_task_outcome": False,
        "actuation": None,
        "valid": True,
    }
    return {**body, "artifact_digest": _canonical_digest(body)}


@dataclass(frozen=True)
class LoadedRecoveryEnvelopeArtifact:
    path: Path
    sha256: str
    artifact_digest: str
    recovery_horizon_seconds: float
    envelopes: Mapping[tuple[str, str, str], RecoveryTimeEnvelope]

    def provenance_mapping(self) -> Mapping[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "artifact_digest": self.artifact_digest,
            "recovery_horizon_seconds": self.recovery_horizon_seconds,
            "envelope_keys": [list(key) for key in sorted(self.envelopes)],
            "runtime_uses_point_estimate": False,
        }


def load_recovery_envelope_artifact(
    path: Path,
) -> LoadedRecoveryEnvelopeArtifact:
    source = path.resolve()
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecoveryEnvelopeArtifactError("cannot read envelope artifact") from exc
    if (
        value.get("schema_version") != SCHEMA
        or value.get("valid") is not True
        or value.get("runtime_uses_point_estimate") is not False
        or value.get("actuation") is not None
    ):
        raise RecoveryEnvelopeArtifactError("invalid recovery envelope artifact")
    body = dict(value)
    observed_digest = str(body.pop("artifact_digest", ""))
    if observed_digest != _canonical_digest(body):
        raise RecoveryEnvelopeArtifactError("envelope artifact digest mismatch")
    rows = list(value.get("recovery_time_envelopes") or ())
    envelopes = tuple(_envelope_from_mapping(item) for item in rows)
    by_key = {item.key: item for item in envelopes}
    if not envelopes or len(by_key) != len(envelopes):
        raise RecoveryEnvelopeArtifactError("envelope keys must be nonempty and unique")
    horizons = {float(item.calibration_horizon_seconds) for item in envelopes}
    if len(horizons) != 1:
        raise RecoveryEnvelopeArtifactError("envelopes use different horizons")
    return LoadedRecoveryEnvelopeArtifact(
        path=source,
        sha256=_sha256(source),
        artifact_digest=observed_digest,
        recovery_horizon_seconds=next(iter(horizons)),
        envelopes=by_key,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact = compile_recovery_envelope_artifact(args.input)
    _atomic_write(args.output.resolve(), artifact)
    print(json.dumps({"output": str(args.output.resolve()), "valid": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
