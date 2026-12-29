import copy
import json
from pathlib import Path

import pytest

from cmm import recovery_artifact as artifacts


SOURCE = (
    Path(__file__).resolve().parents[2]
    / "results/ame_phase1/opencode_qwen4b_1p7b/"
    "exact_v2_recovery_round0_r11_20260805.json"
)


def test_r11_compiles_to_typed_interval_not_point_estimate(tmp_path):
    value = artifacts.compile_recovery_envelope_artifact(SOURCE)
    path = tmp_path / "envelope.json"
    path.write_text(json.dumps(value), encoding="utf-8")

    loaded = artifacts.load_recovery_envelope_artifact(path)
    assert list(loaded.envelopes) == [
        (
            "opencode-parent-qwen3-4b",
            "HOST_ELIGIBLE_WITH_DISCARD_FALLBACK",
            "TOKENS",
        )
    ]
    envelope = next(iter(loaded.envelopes.values()))
    assert (envelope.minimum_extent, envelope.maximum_extent) == (411, 2787)
    assert envelope.recovery_seconds(1982) == (0.0, 2.0)
    assert envelope.recovery_seconds(204) == (0.0, 2.0)
    assert envelope.covers(204) is True
    assert envelope.covers(2788) is True
    assert envelope.recovery_seconds(2788) == (0.0, 2.0)
    assert envelope.calibration_horizon_seconds == 2.0
    assert value["runtime_uses_point_estimate"] is False


def test_loader_rejects_resigned_point_estimate_mode(tmp_path):
    value = copy.deepcopy(artifacts.compile_recovery_envelope_artifact(SOURCE))
    value["runtime_uses_point_estimate"] = True
    body = dict(value)
    body.pop("artifact_digest")
    value["artifact_digest"] = artifacts._canonical_digest(body)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(artifacts.RecoveryEnvelopeArtifactError, match="invalid"):
        artifacts.load_recovery_envelope_artifact(path)


def test_compiler_rejects_incomplete_probe_terminal(tmp_path):
    value = json.loads(SOURCE.read_text())
    value["pair_results"] = value["pair_results"][:-1]
    path = tmp_path / "incomplete.json"
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(artifacts.RecoveryEnvelopeArtifactError, match="incomplete"):
        artifacts.compile_recovery_envelope_artifact(path)
