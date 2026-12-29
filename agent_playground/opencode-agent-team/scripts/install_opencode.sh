#!/usr/bin/env bash
set -euo pipefail

scene_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
install_dir="${scene_dir}/.opencode"
opencode_version="${OPENCODE_VERSION:-1.16.2}"

npm install --prefix "${install_dir}" --no-save --ignore-scripts=false "opencode-ai@${opencode_version}"
binary="${install_dir}/node_modules/.bin/opencode"
"${binary}" --version
printf 'OpenCode installed. Export:\n  export OPENCODE_BIN=%q\n' "${binary}"
