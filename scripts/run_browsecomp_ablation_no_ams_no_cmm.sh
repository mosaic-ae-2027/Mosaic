#!/usr/bin/env bash
set -euo pipefail
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_browsecomp_ablation_case.sh" NO_AMS_NO_CMM
