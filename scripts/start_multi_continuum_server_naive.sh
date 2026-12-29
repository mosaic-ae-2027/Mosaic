#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND=continuum exec "${script_dir}/start_multi_vllm_server_naive.sh" "$@"
