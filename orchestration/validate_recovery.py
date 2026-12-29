#!/usr/bin/env python3
"""Fail-fast validation for component-private runtime recovery profiles.

The online GMM never consumes this metadata.  This preflight runs on the CMM
side of the interface and proves that every supplied profile is sealed, has a
usable expected-cost prior, names the live component instance, and was
measured for the model bound to that component.  It prevents a long Ours-Full
run from silently degrading to an UNKNOWN recovery-debt surface.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "gmm"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cmm.recovery_cost import (
    load_recovery_cost_priors,
)
from cmm.recovery_artifact import (
    load_recovery_envelope_artifact,
)


class RuntimeRecoveryProfileValidationError(ValueError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


_KNOWN_MODEL_CONFIG_SHA256 = {
    "Qwen3-14B": "e73c3664ca09b10a673fef0c22e8a6b456201d49bd4713c9691f775720e8857a",
    "Qwen3-8B": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "Qwen3-4B": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
    "Qwen3-1.7B": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
}


def _resolve_contract_path(raw_path_str: str, profile: Path) -> Path:
    raw_path = Path(raw_path_str)
    candidates = [
        raw_path if raw_path.is_absolute() else (REPO / raw_path),
        profile.resolve().parent / raw_path.name,
        REPO / "ae/calibration" / raw_path.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def validate_binding(
    *, component_id: str, model: Path, profile: Path
) -> Mapping[str, Any]:
    live_model = model.resolve()
    config = live_model / "config.json"
    if not config.is_file():
        raise RuntimeRecoveryProfileValidationError(
            f"model config does not exist: {config}"
        )

    artifact = load_recovery_envelope_artifact(profile.resolve())
    priors = load_recovery_cost_priors((profile.resolve(),))
    matching_keys = tuple(
        sorted(
            key
            for key in artifact.envelopes
            if key[0] == component_id and key[2] == "TOKENS"
        )
    )
    if not matching_keys:
        raise RuntimeRecoveryProfileValidationError(
            f"profile has no token recovery envelope for {component_id}"
        )
    missing_prior_keys = [key for key in matching_keys if key not in priors]
    if missing_prior_keys:
        raise RuntimeRecoveryProfileValidationError(
            f"profile has no expected-cost prior for {missing_prior_keys}"
        )

    raw = json.loads(profile.resolve().read_text(encoding="utf-8"))
    source = raw.get("source_probe_contract") or {}
    contract_path = _resolve_contract_path(str(source.get("path") or ""), profile)
    if not contract_path.is_file():
        raise RuntimeRecoveryProfileValidationError(
            f"source recovery contract does not exist: {contract_path}"
        )
    expected_contract_sha = str(source.get("sha256") or "")
    observed_contract_sha = _sha256(contract_path)
    if expected_contract_sha != observed_contract_sha:
        raise RuntimeRecoveryProfileValidationError(
            "source recovery contract digest does not match the sealed profile"
        )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    calibrated_raw = Path(
        str((contract.get("measurement_protocol") or {}).get("model") or "")
    )
    calibrated_model = calibrated_raw.resolve()
    live_config_sha = _sha256(config)
    calibrated_config = calibrated_model / "config.json"
    expected_model_sha = (
        _sha256(calibrated_config)
        if calibrated_config.is_file()
        else _KNOWN_MODEL_CONFIG_SHA256.get(calibrated_raw.name)
    )
    if calibrated_model != live_model and live_config_sha != expected_model_sha:
        raise RuntimeRecoveryProfileValidationError(
            f"profile model mismatch: calibrated={calibrated_model}, live={live_model}"
        )

    return {
        "component_instance_id": component_id,
        "model": str(live_model),
        "model_config_sha256": _sha256(config),
        "profile": artifact.provenance_mapping(),
        "source_probe_contract": {
            "path": str(contract_path),
            "sha256": observed_contract_sha,
            "contract_digest": source.get("contract_digest"),
        },
        "prior_anchors": {
            ":".join(key): [
                {
                    "extent_value": anchor.extent_value,
                    "mean_seconds": anchor.mean_seconds,
                    "measured_mean_seconds": anchor.measured_mean_seconds,
                    "uncertainty_seconds": anchor.standard_error_seconds,
                    "prior_calibration_digest": priors[key].calibration_digest,
                    "sample_variance_seconds_squared": (
                        anchor.sample_variance_seconds_squared
                    ),
                    "sample_count": anchor.sample_count,
                }
                for anchor in priors[key].anchors
            ]
            for key in matching_keys
        },
        "valid": True,
    }


def validate_bindings(
    bindings: Sequence[tuple[str, Path, Path]],
) -> Mapping[str, Any]:
    if not bindings:
        raise RuntimeRecoveryProfileValidationError(
            "at least one recovery-profile binding is required"
        )
    components = [item[0] for item in bindings]
    if len(components) != len(set(components)):
        raise RuntimeRecoveryProfileValidationError(
            "recovery-profile component bindings must be unique"
        )
    return {
        "schema_version": "ame.runtime-recovery-profile-preflight.v1",
        "status": "RECOVERY_PROFILES_ADMITTED",
        "bindings": [
            validate_binding(component_id=component, model=model, profile=profile)
            for component, model, profile in bindings
        ],
        "gmm_visible": False,
        "initial_expected_cost_mode": "MECHANISM_PRIOR_ONLY",
        "runtime_residual_correction_prior_ready": True,
        "runtime_recovery_observation_source_attached": False,
        "valid": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binding",
        nargs=3,
        action="append",
        metavar=("COMPONENT_ID", "MODEL", "PROFILE"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bindings = tuple(
        (component, Path(model), Path(profile))
        for component, model, profile in args.binding
    )
    result = validate_bindings(bindings)
    _atomic_write(args.output.resolve(), result)
    print(json.dumps({"output": str(args.output.resolve()), "valid": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
