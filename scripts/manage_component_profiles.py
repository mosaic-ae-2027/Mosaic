#!/usr/bin/env python3
"""Build, freeze, and restore deployment-bound CMM profile snapshots."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "gmm"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cmm.profile_snapshot import (  # noqa: E402
    build_deployment_descriptor,
    freeze_profile_snapshot,
    restore_profile_snapshot,
    write_deployment_descriptor,
)


def _pairs(values: list[str], option: str) -> dict[str, str]:
    result = {}
    for raw in values:
        key, separator, value = raw.partition("=")
        if not separator or not key.strip() or not value:
            raise ValueError(f"{option} must be NAME=VALUE")
        if key.strip() in result:
            raise ValueError(f"{option} key is duplicated: {key.strip()}")
        result[key.strip()] = value
    return result


def _gpu_hardware(device_ids: str) -> tuple[dict[str, str], ...]:
    requested = tuple(
        int(value) for value in device_ids.split(",") if value.strip()
    )
    if not requested:
        return ()
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    by_index = {}
    for line in output.splitlines():
        index, name, driver = (value.strip() for value in line.split(",", 2))
        by_index[int(index)] = {
            "logical_device_index": int(index),
            "product": name,
            "driver": driver,
        }
    missing = set(requested) - set(by_index)
    if missing:
        raise ValueError(f"GPU identities are unavailable: {sorted(missing)}")
    return tuple(by_index[index] for index in requested)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    describe = commands.add_parser("describe")
    describe.add_argument("--output", type=Path, required=True)
    describe.add_argument("--identity", action="append", default=[])
    describe.add_argument("--artifact", action="append", default=[])
    describe.add_argument("--gpu-ids", default="")

    freeze = commands.add_parser("freeze")
    freeze.add_argument("--profiles", type=Path, required=True)
    freeze.add_argument("--deployment", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)

    restore = commands.add_parser("restore")
    restore.add_argument("--snapshot", type=Path, required=True)
    restore.add_argument("--deployment", type=Path, required=True)
    restore.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "describe":
        descriptor = build_deployment_descriptor(
            identities=_pairs(args.identity, "--identity"),
            artifacts=_pairs(args.artifact, "--artifact"),
            hardware=_gpu_hardware(args.gpu_ids),
        )
        path = write_deployment_descriptor(args.output, descriptor)
        value = json.loads(path.read_text(encoding="utf-8"))
        print(value["deployment_fingerprint"])
    elif args.command == "freeze":
        print(
            freeze_profile_snapshot(
                profile_directory=args.profiles,
                deployment_descriptor_path=args.deployment,
                output_directory=args.output,
            )
        )
    else:
        restored = restore_profile_snapshot(
            snapshot_directory=args.snapshot,
            deployment_descriptor_path=args.deployment,
            output_directory=args.output,
        )
        print(json.dumps([str(path) for path in restored]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
