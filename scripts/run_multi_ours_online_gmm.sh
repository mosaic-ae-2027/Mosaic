#!/usr/bin/env bash
# Run ONE online-Ours workload case against already-running engines.
#
# This is the single-case attach driver.  It starts the sidecar, online GMM,
# telemetry, and one workload, but it deliberately does not start or restart
# SGLang.  For an independent RPS sweep (fresh engines + fresh controller per
# RPS), use scripts/run_multiple_ours_online_gmm.sh instead.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The independent sweep executes an immutable copy of this long-lived
# wrapper.  That copy lives under the case artifact directory, so retain the
# original repository root explicitly.  Without a frozen copy, editing this
# script while a multi-hour workload is running can move Bash's source offset
# and corrupt the post-workload tail even though the workload itself succeeds.
REPO_DIR="${OURS_REPO_DIR_OVERRIDE:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON="${PYTHON:-/usr/bin/python3.12}"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}/gmm:${REPO_DIR}/kvcached:${REPO_DIR}:${REPO_DIR}/agent_playground/opencode-agent-team/src${PYTHONPATH:+:${PYTHONPATH}}"
RUN_ID="${RUN_ID:-ours-online-$(date -u +%Y%m%d-%H%M%S)-$$}"
# These are intentionally separate namespaces.  CONTRACT_MODE selects the
# AME contract cohort/metadata used by the controller; WORKLOAD_MODE controls
# whether OpenCode records or replays model calls.
CONTRACT_MODE="${CONTRACT_MODE:-primary_w32}"
WORKLOAD_MODE="${WORKLOAD_MODE:-replay}"
# Empty means the unlimited-RPS case.  The independent-RPS sweep wrapper sets
# this to exactly one finite value for each fresh case.  Keep the default
# empty: multiple values would incorrectly run several RPS points under one
# controller and one semantic journal.
WORKLOAD_TASK_RPS="${WORKLOAD_TASK_RPS-}"
WORKLOAD_LIMIT="${WORKLOAD_LIMIT:-}"
# A single-case controller must never own a whitespace-separated sweep.  The
# sweep wrapper calls this script once per value and supplies one scalar.
if [[ "${WORKLOAD_TASK_RPS}" =~ [[:space:]] ]]; then
  echo "[ours] run_multi_ours_online_gmm.sh accepts one RPS value only; use run_multiple_ours_online_gmm.sh for a sweep" >&2
  exit 2
fi
# Default to the live, component-opaque mechanism: component-private quotes,
# materialized remaining-route backpressure, confidence-bounded byte probes,
# and OS-sanctioned semantic Pareto descent.  The default quote domain is
# compiled from the live byte pool, component allocation units, and public
# admission floors.  Candidate names such as q64 are audit labels, not a
# method-level limit; sequential evidence and CMM previews decide how far the
# controller may walk in either direction.
GMM_ARM="${GMM_ARM:-OURS_FULL}"
CMM_POLICY="${CMM_POLICY:-FULL}"
AMS_ENABLE="${AMS_ENABLE:-1}"
GMM_ACTUATION="${GMM_ACTUATION:-1}"
if [[ "${CMM_POLICY}" != "FULL" && "${CMM_POLICY}" != "NATIVE" && "${CMM_POLICY}" != "OS" ]]; then
  echo "[ours] CMM_POLICY must be FULL, NATIVE, or OS" >&2
  exit 2
fi
if [[ "${AMS_ENABLE}" != "0" && "${AMS_ENABLE}" != "1" ]]; then
  echo "[ours] AMS_ENABLE must be 0 or 1" >&2
  exit 2
fi
if [[ "${GMM_ACTUATION}" != "0" && "${GMM_ACTUATION}" != "1" ]]; then
  echo "[ours] GMM_ACTUATION must be 0 or 1" >&2
  exit 2
fi
if [[ "${AMS_ENABLE}" == "0" && "${GMM_ARM}" != "OURS_OS" ]]; then
  echo "[ours] no-AMS mode requires GMM_ARM=OURS_OS" >&2
  exit 2
fi
if [[ "${AMS_ENABLE}" == "0" && "${CMM_POLICY}" == "FULL" ]]; then
  echo "[ours] no-AMS mode requires CMM_POLICY=OS or NATIVE" >&2
  exit 2
fi
SEMANTIC_JOURNAL_STORAGE="${SEMANTIC_JOURNAL_STORAGE:-APPEND_ONLY_LATEST_V2}"
TIMEOUT_S="${TIMEOUT_S:-14400}"
# Full CMM stamps execute at an inference-scheduler safe point. Three-second
# polling materialized both radix trees twenty times per minute and produced
# periodic 50--400 ms batch gaps even when no budget action followed. Ten
# seconds remains online relative to multi-minute agent phases while cutting
# synchronous captures and sidecar lattice lowering by 70%. The pressure
# batching policy preserves response amplitude with fewer control ticks.
CONTROL_INTERVAL_S="${CONTROL_INTERVAL_S:-10}"
# Observe two default control cuts after an action before admitting feedback.
# This is an action-effect window, not a slower controller: telemetry and
# feasibility recovery continue every control tick, while an optimization
# correction waits long enough for the public service state to reflect the
# preceding budget change.  Service-feasibility recovery bypasses this dwell.
MIN_DWELL_S="${MIN_DWELL_S:-20}"
# Agent traces publish semantic snapshots at request/phase boundaries rather
# than every controller tick.  A three-second gap therefore reset persistence
# during ordinary tool/LLM phases; ten seconds still rejects genuinely stale
# evidence while allowing two coherent snapshots to authorize the next byte
# probe.
MAXIMUM_EVIDENCE_GAP_S="${MAXIMUM_EVIDENCE_GAP_S:-10}"
SEMANTIC_ACTION_LEASE_S="${SEMANTIC_ACTION_LEASE_S:-3}"
REQUIRED_STABLE_CUTS="${REQUIRED_STABLE_CUTS:-2}"
MIN_COMPONENT_BUDGET_GIB="${MIN_COMPONENT_BUDGET_GIB:-3}"
# A warming cost surface may use a bounded component-opaque semantic pressure
# response.  Action count is only a non-binding runaway guard: the method's
# effective bounds are the cumulative byte tranche, a CMM-guided geometric
# per-action trust region, a two-cut feedback dwell, and a fresh opaque CMM
# service breakpoint.  Feedback starts at the preceding realized movement and
# doubles its search radius only after the CMM certifies that waiting demand
# has no service breakpoint within the current radius.  It therefore finds the
# first useful discrete point instead of jumping directly to an endpoint.
# If donor fragmentation exposes only sub-breakpoint moves, weighted waiting
# debt is compared with the profiled transition upper before a bounded series
# of those moves is accumulated; service progress, not a byte move, resets
# that debt.
# Service-feasibility recovery bypasses these optimization bounds.
MAXIMUM_PROBE_ACTIONS_PER_DIRECTION="${MAXIMUM_PROBE_ACTIONS_PER_DIRECTION:-64}"
# ``movement_bytes`` is component-opaque budget transport: the larger of all
# increases and all decreases in the public budget vector.  A byte transferred
# from one component to another is therefore charged once, while bytes drawn
# from or returned to the pool reserve are still charged.  A 16-GiB episode
# cap permits at most 16 GiB of actual transport before persistent public
# pressure must authorize an extension.
MAXIMUM_PROBE_MOVEMENT_BYTES="${MAXIMUM_PROBE_MOVEMENT_BYTES:-17179869184}"
# Replenish the bounded episode only after sustained public pressure has left
# no aligned candidate.  At the default 10-second control interval this is a
# 300-second pressure dwell; it prevents transient empty domains from causing
# repeated probes while avoiding a permanent freeze under a long-lived queue.
PROBE_REARM_AFTER_IDLE_CUTS="${PROBE_REARM_AFTER_IDLE_CUTS:-30}"
# A base episode preserves readiness for a latent PL alternative.  If that
# credit is exhausted while the same PL-aligned receiver remains backlogged
# and the donor has no public pending work, grant one smaller second tranche
# instead of pinning the allocation forever.  The default extension permits
# another 8 GiB of actual component-opaque budget transport.
PERSISTENT_PRESSURE_EXTENSION_AFTER_CUTS="${PERSISTENT_PRESSURE_EXTENSION_AFTER_CUTS:-30}"
PERSISTENT_PRESSURE_EXTENSION_BYTES="${PERSISTENT_PRESSURE_EXTENSION_BYTES:-8589934592}"
MAX_PERSISTENT_PRESSURE_EXTENSIONS_PER_DIRECTION="${MAX_PERSISTENT_PRESSURE_EXTENSIONS_PER_DIRECTION:-1}"
# Scale-free PL trust region used after the startup reserve is consumed.  The
# controller records the budget at the beginning of a route-pressure episode
# and permits a return destination to shrink by at most this fraction over the
# *whole unchanged episode*.  This is deliberately cumulative: resetting the
# fraction after every q32/q16/q8 move was the failure mode that evicted parent
# continuations before their return requests arrived.  The bound is expressed
# only in public component bytes and route signs; CMM terminals and admission
# floors remain the hard bounds.
# The first online run reached a false floor: 35% of the episode-start
# parent budget was still reserved even after the public queue pressure had
# persisted for several minutes.  Keep a component-opaque safety margin, but
# allow the CMM terminal and its private retention plan (rather than this
# coarse episode guard) to determine the final feasible parent floor.
MAXIMUM_PROTECTED_SHRINK_FRACTION="${MAXIMUM_PROTECTED_SHRINK_FRACTION:-0.50}"
# The fallback pressure probe is disabled for the first few sparse semantic
# cuts.  This prevents startup transients (one or two roots briefly observed
# on one model) from being interpreted as a stable global pressure direction.
# It uses only the public PL frontier and remains independent of component
# type or private cache state.
MINIMUM_PROBE_ACTIVE_ROOT_COUNT="${MINIMUM_PROBE_ACTIVE_ROOT_COUNT:-8}"
# When the ordinary expected-cost comparison is uncertainty-blocked, a
# persistent public queue difference of this size allows Ours-Full to batch a
# PL-aligned pressure response.  The counter is part of the common component
# service contract; it carries no LLM/page-specific meaning.
MINIMUM_MATERIALIZED_PENDING_IMBALANCE="${MINIMUM_MATERIALIZED_PENDING_IMBALANCE:-4}"
TELEMETRY_INTERVAL_S="${TELEMETRY_INTERVAL_S:-2}"
# Prometheus /metrics is diagnostic only. Calling it from the live telemetry
# loop enters the SGLang HTTP/control path and creates a repeatable
# minute-aligned GPU gap on this engine. Keep it disabled for performance runs;
# set METRICS_INTERVAL_S explicitly for a diagnostic run.
METRICS_INTERVAL_S="${METRICS_INTERVAL_S:-0}"
METRICS_TIMEOUT_S="${METRICS_TIMEOUT_S:-0.5}"
# ServingInfo is a diagnostic input to the opaque quote surface, not a
# scheduler clock.  A 250-ms flush is ample for a 3-s GMM tick and avoids a
# mmap/fsync path on every scheduler iteration.
SERVING_SAMPLE_INTERVAL_MS="${SERVING_SAMPLE_INTERVAL_MS:-250}"
# Polling a latest-value sidecar more often than it publishes only burns a
# CPU core; actions remain event-driven by the atomic sidecar replacement.
CONTROLLER_POLL_INTERVAL_S="${CONTROLLER_POLL_INTERVAL_S:-0.5}"
# An action-grade donor preview may walk a radix eviction frontier. If the CMM
# rejects the exact same source/target, do not repeat that scan on every PL
# cut. A drained donor or service-liveness recovery re-arms immediately;
# otherwise public donor completions re-arm after a bounded interval. This
# remains component-neutral and avoids both 10-second scan storms and the old
# 300-second blind interval while live state changes underneath the GMM.
INFEASIBLE_BINDING_BACKOFF_S="${INFEASIBLE_BINDING_BACKOFF_S:-30}"
INFEASIBLE_BINDING_PROGRESS_RETRY_S="${INFEASIBLE_BINDING_PROGRESS_RETRY_S:-30}"
INFEASIBLE_BINDING_PROGRESS_RETRY_COMPLETIONS="${INFEASIBLE_BINDING_PROGRESS_RETRY_COMPLETIONS:-8}"
# HTTP liveness probes enter the same SGLang control path as inference.  Under
# saturation, the old 10-second probe repeatedly timed out on /health and then
# issued /get_model_info, producing synchronized control-plane work in both
# engines.  A performance run already fails closed when the quote sidecar or
# controller loses a component terminal, and the outer launcher owns the
# engine process group.  Keep active HTTP probing opt-in for diagnostics; 0
# disables it without weakening the controller/sidecar fail-closed checks.
ENGINE_HEALTH_INTERVAL_S="${ENGINE_HEALTH_INTERVAL_S:-0}"
ENGINE_HEALTH_FAILURE_TOLERANCE="${ENGINE_HEALTH_FAILURE_TOLERANCE:-3}"
# The source program declares only an option, not a profiled future trace:
# while the lead continuation is live it MAY_CALL one of three roles, all of
# which route to the child component.  The interval policy preserves enough
# byte elasticity for both STAY and CALL until the runtime materializes one
# branch; it does not preload the child or assume a call count/probability.
SEMANTIC_BACKPRESSURE_PRIORITY_MODEL="${SEMANTIC_BACKPRESSURE_PRIORITY_MODEL:-CONTINUATION_ALTERNATIVE_INTERVAL}"
# Keep a bounded set of highest-value PL continuations protected inside each
# CMM.  This preserves resize elasticity: a semantic plan must not make every
# donor page non-evictable when the opaque GMM needs a later large move.
AME_CMM_RETENTION_MAX_SCOPES="${AME_CMM_RETENTION_MAX_SCOPES:-8}"
export AME_CMM_RETENTION_MAX_SCOPES
PROGRAM_EFFECTS_PATH="${PROGRAM_EFFECTS_PATH:-${REPO_DIR}/orchestration/configs/opencode_agent_team_program_effects_v1.json}"
# Model-pair deployment inputs.  They affect live geometry and private CMM
# calibration, not the component-opaque GMM ranking rule.
PARENT_MODEL="${PARENT_MODEL:-/opt/mosaic-ae/models/Qwen3-8B}"
CHILD_MODEL="${CHILD_MODEL:-/opt/mosaic-ae/models/Qwen3-4B}"
PARENT_TP="${PARENT_TP:-1}"
CHILD_TP="${CHILD_TP:-1}"
source "${REPO_DIR}/scripts/ours_deployment.sh"
resolve_ours_deployment "${REPO_DIR}" "${PYTHON}" "${PARENT_MODEL}" "${CHILD_MODEL}"
if [[ -z "${ENGINE_CONFIG:-}" ]]; then
  ENGINE_CONFIG="${OURS_DEPLOYMENT_ENGINE_CONFIG}"
fi
if [[ -z "${ENGINE_CONFIG}" ]]; then
  echo "Set ENGINE_CONFIG for an unregistered model pair." >&2
  exit 2
fi
AME_POOL_INITIALIZER="${AME_POOL_INITIALIZER:-${REPO_DIR}/orchestration/initialize_pool.py}"
AME_CONTRACT_PATH="${AME_CONTRACT_PATH:-}"
MODEL_PAIR_CONTRACT_AUTO="${MODEL_PAIR_CONTRACT_AUTO:-0}"
# Recompile a component-opaque local candidate neighborhood after each
# committed resize.  This keeps reverse moves inside the calibrated trust
# region when semantic pressure changes direction during a long replay.
QUOTE_DOMAIN_PROFILE="${QUOTE_DOMAIN_PROFILE:-adaptive_bounded_geometric}"
# Until a qualified transition table is attached, use a conservative public
# setup-cost upper bound.  This is a deployment calibration input, not a
# model-independent GMM constant; measure it again for a new model pair and
# pass TRANSITION_UPPER_S explicitly.  The fallback semantic path separately
# amortizes setup cost by selecting the farthest safe point inside its byte
# trust region.
TRANSITION_UPPER_S="${TRANSITION_UPPER_S:-3}"
RUNTIME_ROOT="${RUNTIME_ROOT:-${REPO_DIR}/results/ours_runtime/${RUN_ID}}"
# Keep agent-workload results in the canonical OpenCode runs directory.  The
# runtime root remains the home for controller, telemetry, admission, and
# other per-case evidence.  Callers may still set WORKLOAD_OUTPUT_ROOT when a
# separate artifact destination is explicitly required.
WORKLOAD_OUTPUT_ROOT="${WORKLOAD_OUTPUT_ROOT:-${REPO_DIR}/agent_playground/opencode-agent-team/runs}"
# Customize only the readable method portion of the workload directory name.
# For example, WORKLOAD_NAME_PREFIX=paper-ours produces
# paper-ours-qwen3-8b-qwen3-4b-rps-0.012-<utc-stamp>.  OUTPUT_PREFIX remains
# a backwards-compatible full-prefix override.
WORKLOAD_NAME_PREFIX="${WORKLOAD_NAME_PREFIX:-ours-full}"
POOL_JOURNAL="${POOL_JOURNAL:-}"
ADMISSION_REPORT="${AME_ADMISSION_REPORT:-}"
model_tag() {
  basename "$1" | tr '[:upper:]' '[:lower:]' | sed 's/\./p/g; s/[^a-z0-9-]/-/g; s/--*/-/g'
}
PARENT_MODEL_TAG="$(model_tag "${PARENT_MODEL}")"
CHILD_MODEL_TAG="$(model_tag "${CHILD_MODEL}")"
PARENT_PORT="${PARENT_PORT:-8000}"
CHILD_PORT="${CHILD_PORT:-8001}"
PARENT_IPC="${AME_PARENT_IPC:-${PARENT_IPC:-ours_opencode_parent_${PARENT_MODEL_TAG//-/_}_${PARENT_PORT}}}"
CHILD_IPC="${AME_CHILD_IPC:-${CHILD_IPC:-ours_opencode_child_${CHILD_MODEL_TAG//-/_}_${CHILD_PORT}}}"
PARENT_ID="${AME_PARENT_COMPONENT_ID:-${PARENT_COMPONENT_ID:-opencode-parent-${PARENT_MODEL_TAG}}}"
CHILD_ID="${AME_CHILD_COMPONENT_ID:-${CHILD_COMPONENT_ID:-opencode-child-${CHILD_MODEL_TAG}}}"

# CPU isolation is enabled automatically on hosts with at least 24 logical
# CPUs.  The two SGLang schedulers use the first 16 CPUs, while the online
# controller/sidecar and the agent workload are kept on disjoint sets.  This
# prevents host-side Docker and controller activity from preempting scheduler
# threads during a GPU batch.  Override the sets, or use CPU_AFFINITY=0 for an
# unrestricted run.
# Keep inference and workload processes unrestricted by default.  CPU
# isolation remains an explicit ablation (CPU_AFFINITY=1), rather than a
# hidden performance constraint on the main Ours result.
CPU_AFFINITY="${CPU_AFFINITY:-0}"
CPU_COUNT="$("${PYTHON}" -c 'import os; print(len(os.sched_getaffinity(0)))' 2>/dev/null || echo 0)"
if [[ "${CPU_AFFINITY}" == "auto" ]]; then
  if command -v taskset >/dev/null 2>&1 && ((CPU_COUNT >= 24)); then
    CPU_AFFINITY=1
  else
    CPU_AFFINITY=0
  fi
fi
CONTROL_CPUSET="${CONTROL_CPUSET:-}"
WORKLOAD_CPUSET="${WORKLOAD_CPUSET:-}"
# The current nested Docker daemon (mizar/cgroupfs) cannot create a child
# cpuset cgroup.  Keep the Docker-level option opt-in for environments where
# it is supported; the default uses an in-container taskset probe instead.
DOCKER_CPUSET_ENABLE="${DOCKER_CPUSET_ENABLE:-0}"
CONTROL_NICE="${CONTROL_NICE:-10}"
TELEMETRY_NICE="${TELEMETRY_NICE:-15}"
if [[ "${CPU_AFFINITY}" == "1" ]] && ! command -v taskset >/dev/null 2>&1; then
  echo "[ours] taskset is unavailable; disabling CPU affinity" >&2
  CPU_AFFINITY=0
fi

cpu_slice() {
  "${PYTHON}" - "$1" "$2" <<'PY'
import os, sys

cpus = sorted(os.sched_getaffinity(0))[int(sys.argv[1]):int(sys.argv[2])]
if not cpus:
    raise SystemExit("empty CPU-affinity slice")
ranges = []
start = previous = cpus[0]
for cpu in cpus[1:]:
    if cpu == previous + 1:
        previous = cpu
        continue
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    start = previous = cpu
ranges.append(str(start) if start == previous else f"{start}-{previous}")
print(",".join(ranges))
PY
}

if [[ "${CPU_AFFINITY}" == "1" ]]; then
  CONTROL_CPUSET="${CONTROL_CPUSET:-$(cpu_slice 16 20)}"
  WORKLOAD_CPUSET="${WORKLOAD_CPUSET:-$(cpu_slice 20 "${CPU_COUNT}")}"
  taskset -c "${CONTROL_CPUSET}" true >/dev/null
  taskset -c "${WORKLOAD_CPUSET}" true >/dev/null
fi

if [[ -z "${ADMISSION_REPORT}" ]]; then
  # Never silently reuse a previous run's IPC receipt.  The server launcher
  # emits one admission.json per runtime directory; choose the newest one
  # unless the caller explicitly supplies AME_ADMISSION_REPORT.
  ADMISSION_REPORT="$(find "${REPO_DIR}/results/ours_runtime" -type f -name admission.json \
    -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
fi
if [[ -z "${POOL_JOURNAL}" && -n "${ADMISSION_REPORT}" ]]; then
  POOL_JOURNAL="$(${PYTHON} - "${ADMISSION_REPORT}" <<'PY'
import json, sys
x = json.load(open(sys.argv[1], encoding="utf-8"))
print(x["pool_journal_path"])
PY
  )"
fi
if [[ -z "${POOL_JOURNAL}" || ! -f "${POOL_JOURNAL}" ]]; then
  echo "Set AME_ADMISSION_REPORT or POOL_JOURNAL to the live pool journal." >&2
  exit 2
fi
POOL_JOURNAL="$(realpath "${POOL_JOURNAL}")"
if [[ -z "${ADMISSION_REPORT}" ]]; then
  ADMISSION_REPORT="$(dirname "${POOL_JOURNAL}")/admission.json"
fi
if [[ ! -f "${ADMISSION_REPORT}" ]]; then
  echo "Admission report does not exist: ${ADMISSION_REPORT}" >&2
  exit 2
fi

if [[ ! -f "${ENGINE_CONFIG}" ]]; then
  echo "Engine config does not exist: ${ENGINE_CONFIG}" >&2
  exit 2
fi
if [[ "${PARENT_PORT}" != "8000" || "${CHILD_PORT}" != "8001" ]]; then
  mkdir -p "${RUNTIME_ROOT}"
  _PORT_ENGINE_CONFIG="${RUNTIME_ROOT}/engine-config-${PARENT_PORT}-${CHILD_PORT}.json"
  "${PYTHON}" - "${ENGINE_CONFIG}" "${_PORT_ENGINE_CONFIG}" "${PARENT_PORT}" "${CHILD_PORT}" <<'PYCFG'
import json, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
pp, cp = int(sys.argv[3]), int(sys.argv[4])
for k, v in (cfg.get("engines") or {}).items():
    if "parent" in str(v.get("component_id", "")) or "main" in k:
        v["port"] = pp; v["admin_url"] = f"http://127.0.0.1:{pp}"
    elif "child" in str(v.get("component_id", "")) or "sub" in k:
        v["port"] = cp; v["admin_url"] = f"http://127.0.0.1:{cp}"
Path(sys.argv[2]).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
PYCFG
  ENGINE_CONFIG="${_PORT_ENGINE_CONFIG}"
fi
if [[ ! -f "${AME_POOL_INITIALIZER}" ]]; then
  echo "Model-pair pool initializer does not exist: ${AME_POOL_INITIALIZER}" >&2
  exit 2
fi

CONTRACT_PATH="${AME_CONTRACT_PATH:-${RUNTIME_ROOT}/runtime-model-pair-contract.json}"
if [[ "${MODEL_PAIR_CONTRACT_AUTO}" == "1" || -z "${AME_CONTRACT_PATH}" ]]; then
  read -r POOL_BUDGET_BYTES POOL_RESERVE_BYTES PARENT_BUDGET_BYTES CHILD_BUDGET_BYTES < <(
    "${PYTHON}" - "${POOL_JOURNAL}" "${PARENT_ID}" "${CHILD_ID}" <<'PY'
import json, sys
pool = json.loads(open(sys.argv[1], encoding="utf-8").read())
budgets = pool.get("component_budgets") or {}
if set(budgets) != {sys.argv[2], sys.argv[3]}:
    raise SystemExit("runtime pool journal component identities do not match launcher")
print(int(pool["pool_budget_bytes"]), int(pool.get("reserve_bytes", 0)), int(budgets[sys.argv[2]]), int(budgets[sys.argv[3]]))
PY
  )
  "${PYTHON}" "${REPO_DIR}/orchestration/build_contract.py" \
    --parent-model "${PARENT_MODEL}" --child-model "${CHILD_MODEL}" \
    --parent-ipc "${PARENT_IPC}" --child-ipc "${CHILD_IPC}" \
    --parent-component-id "${PARENT_ID}" --child-component-id "${CHILD_ID}" \
    --parent-tp "${PARENT_TP}" --child-tp "${CHILD_TP}" \
    --engine-config "${ENGINE_CONFIG}" \
    --pool-budget-bytes "${POOL_BUDGET_BYTES}" \
    --reserve-bytes "${POOL_RESERVE_BYTES}" \
    --pool-parent-budget-bytes "${PARENT_BUDGET_BYTES}" \
    --pool-child-budget-bytes "${CHILD_BUDGET_BYTES}" \
    --pool-reserve-bytes "${POOL_RESERVE_BYTES}" \
    --output "${CONTRACT_PATH}" >/dev/null
fi

mkdir -p "${RUNTIME_ROOT}"
SEMANTIC_JOURNAL="${RUNTIME_ROOT}/online-semantic-journal.json"
GENERATION_BEACON="${RUNTIME_ROOT}/semantic-generation.beacon"
CONTROLLER_OUTPUT="${RUNTIME_ROOT}/controller.json"
SIDECAR_OUTPUT="${RUNTIME_ROOT}/online-quotes.json"
SIDECAR_LOG="${RUNTIME_ROOT}/online-quotes.log"
CONTROLLER_LOG="${RUNTIME_ROOT}/online-budget-actions.log"
TELEMETRY_OUTPUT="${RUNTIME_ROOT}/multi-engine-telemetry.jsonl"
SERVER_LOG_ROOT="$(dirname "${POOL_JOURNAL}")"
SEMANTIC_RETENTION_PLAN_DIR="${SEMANTIC_RETENTION_PLAN_DIR:-${SERVER_LOG_ROOT}/semantic-retention-plans}"
WORKLOAD_RESULT="${RUNTIME_ROOT}/workload-result.json"
PUBLISHER_CONFIG="${RUNTIME_ROOT}/online-semantic-publisher.json"

# Recovery calibration supplies component-opaque recovery bounds to AMS/GMM
# lowering. Select source-sealed profiles per component, not from a
# model-independent default. In NATIVE mode no private retention plan is
# actuated, but the same conservative discard/recompute envelope remains a
# valid upper bound for global decisions.
# Known pairs fail before the long workload if either required profile is
# absent or does not match the live component/model binding.
RECOVERY_CALIBRATION_REQUIRED="${RECOVERY_CALIBRATION_REQUIRED:-auto}"
RECOVERY_CALIBRATION_PARENT="${RECOVERY_CALIBRATION_PARENT:-${OURS_DEPLOYMENT_PARENT_RECOVERY}}"
RECOVERY_CALIBRATION_CHILD="${RECOVERY_CALIBRATION_CHILD:-${OURS_DEPLOYMENT_CHILD_RECOVERY}}"
if [[ "${RECOVERY_CALIBRATION_REQUIRED}" == "auto" ]]; then
  if [[ -n "${RECOVERY_CALIBRATION_PARENT}" && -n "${RECOVERY_CALIBRATION_CHILD}" ]]; then
    RECOVERY_CALIBRATION_REQUIRED=1
  else
    RECOVERY_CALIBRATION_REQUIRED=0
  fi
fi
RECOVERY_CALIBRATION_ARGS=()
for recovery_path in "${RECOVERY_CALIBRATION_PARENT}" "${RECOVERY_CALIBRATION_CHILD}"; do
  if [[ -n "${recovery_path}" && -f "${recovery_path}" ]]; then
    RECOVERY_CALIBRATION_ARGS+=(--recovery-calibration "${recovery_path}")
  elif [[ -n "${recovery_path}" ]]; then
    if [[ "${RECOVERY_CALIBRATION_REQUIRED}" == "1" ]]; then
      echo "[ours] required component recovery calibration unavailable: ${recovery_path}" >&2
      exit 2
    fi
    echo "[ours] optional component recovery calibration unavailable: ${recovery_path}" >&2
  fi
done
if [[ "${RECOVERY_CALIBRATION_REQUIRED}" == "1" && ${#RECOVERY_CALIBRATION_ARGS[@]} -ne 4 ]]; then
  echo "[ours] both component recovery profiles are required for this model pair" >&2
  exit 2
fi
if [[ ${#RECOVERY_CALIBRATION_ARGS[@]} -ne 0 && ${#RECOVERY_CALIBRATION_ARGS[@]} -ne 4 ]]; then
  echo "[ours] recovery profiles must be supplied for both components or neither" >&2
  exit 2
fi
if ((${#RECOVERY_CALIBRATION_ARGS[@]})); then
  "${PYTHON}" "${REPO_DIR}/orchestration/validate_recovery.py" \
    --binding "${PARENT_ID}" "${PARENT_MODEL}" "${RECOVERY_CALIBRATION_PARENT}" \
    --binding "${CHILD_ID}" "${CHILD_MODEL}" "${RECOVERY_CALIBRATION_CHILD}" \
    --output "${RUNTIME_ROOT}/recovery-profile-preflight.json" >/dev/null
  echo "[ours] recovery profiles admitted: ${RUNTIME_ROOT}/recovery-profile-preflight.json"
fi

if [[ "${AMS_ENABLE}" == "1" ]]; then
  "${PYTHON}" - "${PUBLISHER_CONFIG}" "${RUN_ID}" "${SEMANTIC_JOURNAL}" "${GENERATION_BEACON}" "${SEMANTIC_JOURNAL_STORAGE}" <<'PY'
import json, sys
from pathlib import Path
from ams.publisher import build_publisher_config
out = Path(sys.argv[1])
run_id = sys.argv[2]
journal = Path(sys.argv[3])
beacon = Path(sys.argv[4])
storage = sys.argv[5]
cfg = build_publisher_config(
    run_id=run_id,
    semantic_journal_path=journal,
    generation_beacon_path=beacon,
    journal_storage=storage,
)
out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
  export OPENCODE_AME_ONLINE_SEMANTIC_PUBLISHER_CONFIG="${PUBLISHER_CONFIG}"
else
  unset OPENCODE_AME_ONLINE_SEMANTIC_PUBLISHER_CONFIG
fi

export AME_PARENT_IPC="${PARENT_IPC}" AME_CHILD_IPC="${CHILD_IPC}"
export AME_PARENT_COMPONENT_ID="${PARENT_ID}" AME_CHILD_COMPONENT_ID="${CHILD_ID}"
echo "[ours] attaching controller to ${PARENT_IPC} and ${CHILD_IPC}"
echo "[ours] pool journal: ${POOL_JOURNAL}"
if [[ "${AMS_ENABLE}" == "1" ]]; then
  echo "[ours] semantic publisher: ${PUBLISHER_CONFIG}"
else
  echo "[ours] semantic publisher: disabled"
fi
if [[ "${CMM_POLICY}" == "FULL" && "${AMS_ENABLE}" == "1" ]]; then
  echo "[ours] PL retention plans: ${SEMANTIC_RETENTION_PLAN_DIR}"
else
  echo "[ours] CMM policy: ${CMM_POLICY} (private semantic retention disabled)"
fi
if [[ "${GMM_ARM}" == "OURS_FULL" && "${AMS_ENABLE}" == "1" ]]; then
  PL_LABEL="${SEMANTIC_BACKPRESSURE_PRIORITY_MODEL}"
else
  PL_LABEL="disabled (OS-only)"
fi
echo "[ours] GMM method: bounded-geometric (${GMM_ARM}, actuation=${GMM_ACTUATION}, profile=${QUOTE_DOMAIN_PROFILE}, PL=${PL_LABEL})"
if [[ "${METRICS_INTERVAL_S}" == "0" ]]; then
  METRICS_LABEL="disabled (performance-safe)"
else
  METRICS_LABEL="${METRICS_INTERVAL_S}s (diagnostic)"
fi
echo "[ours] CPU isolation: enabled=${CPU_AFFINITY} control=${CONTROL_CPUSET:-all} workload=${WORKLOAD_CPUSET:-all} metrics=${METRICS_LABEL}"

CONTROL_PREFIX=()
TELEMETRY_PREFIX=()
WORKLOAD_PREFIX=()
ACTIVE_WORKLOAD_CPUSET=""
ACTIVE_DOCKER_CPUSET=""
if [[ "${CPU_AFFINITY}" == "1" ]]; then
  CONTROL_PREFIX=(taskset -c "${CONTROL_CPUSET}" nice -n "${CONTROL_NICE}")
  TELEMETRY_PREFIX=(taskset -c "${CONTROL_CPUSET}" nice -n "${TELEMETRY_NICE}")
  WORKLOAD_PREFIX=(taskset -c "${WORKLOAD_CPUSET}" nice -n "${CONTROL_NICE}")
  ACTIVE_WORKLOAD_CPUSET="${WORKLOAD_CPUSET}"
  if [[ "${DOCKER_CPUSET_ENABLE}" == "1" ]]; then
    ACTIVE_DOCKER_CPUSET="${WORKLOAD_CPUSET}"
  fi
else
  # No-affinity is the default experiment setting: leave SGLang and the
  # workload free to use every CPU, but still lower the control-plane
  # priority.  Large append-only semantic epochs can make the controller
  # briefly CPU intensive; without this hint it can preempt an inference
  # scheduler even though no explicit cpuset was requested.
  CONTROL_PREFIX=(nice -n "${CONTROL_NICE}")
  TELEMETRY_PREFIX=(nice -n "${TELEMETRY_NICE}")
fi

# Keep the OS ablation genuinely OS-only.  The receding controller rejects
# semantic backpressure admission for OURS_OS; passing the Full-only flag
# unconditionally would make a later OS run fail before serving any request.
CONTROLLER_PL_ARGS=()
SIDECAR_PL_ARGS=()
SIDECAR_CMM_ARGS=()
SEMANTIC_INPUT_ARGS=()
if [[ "${AMS_ENABLE}" == "0" ]]; then
  SEMANTIC_INPUT_ARGS+=(--os-only)
fi
if [[ "${GMM_ARM}" == "OURS_FULL" && "${AMS_ENABLE}" == "1" ]]; then
  if [[ ! -f "${PROGRAM_EFFECTS_PATH}" ]]; then
    echo "[ours] missing AME program effects: ${PROGRAM_EFFECTS_PATH}" >&2
    exit 2
  fi
  CONTROLLER_PL_ARGS+=(
    --semantic-backpressure-admission
    --semantic-backpressure-priority-model "${SEMANTIC_BACKPRESSURE_PRIORITY_MODEL}"
    --semantic-program-effects "${PROGRAM_EFFECTS_PATH}"
  )
  SIDECAR_PL_ARGS+=(--program-effects "${PROGRAM_EFFECTS_PATH}")
fi
if [[ "${CMM_POLICY}" == "FULL" && "${AMS_ENABLE}" == "1" ]]; then
  mkdir -p "${SEMANTIC_RETENTION_PLAN_DIR}"
  SIDECAR_CMM_ARGS+=(--semantic-retention-plan-dir "${SEMANTIC_RETENTION_PLAN_DIR}")
fi
PROBE_ARGS=(
  --maximum-probe-actions-per-direction "${MAXIMUM_PROBE_ACTIONS_PER_DIRECTION}"
  --maximum-protected-shrink-fraction "${MAXIMUM_PROTECTED_SHRINK_FRACTION}"
  --minimum-probe-active-root-count "${MINIMUM_PROBE_ACTIVE_ROOT_COUNT}"
  --minimum-materialized-pending-imbalance "${MINIMUM_MATERIALIZED_PENDING_IMBALANCE}"
)
if [[ -n "${MAXIMUM_PROBE_MOVEMENT_BYTES}" ]]; then
  PROBE_ARGS+=(--maximum-probe-movement-bytes "${MAXIMUM_PROBE_MOVEMENT_BYTES}")
fi
if [[ -n "${PROBE_REARM_AFTER_IDLE_CUTS}" ]]; then
  PROBE_ARGS+=(--probe-rearm-after-idle-cuts "${PROBE_REARM_AFTER_IDLE_CUTS}")
fi
if [[ "${MAX_PERSISTENT_PRESSURE_EXTENSIONS_PER_DIRECTION}" != "0" ]]; then
  PROBE_ARGS+=(
    --persistent-pressure-extension-after-cuts "${PERSISTENT_PRESSURE_EXTENSION_AFTER_CUTS}"
    --persistent-pressure-extension-bytes "${PERSISTENT_PRESSURE_EXTENSION_BYTES}"
    --maximum-persistent-pressure-extensions-per-direction "${MAX_PERSISTENT_PRESSURE_EXTENSIONS_PER_DIRECTION}"
  )
fi

"${CONTROL_PREFIX[@]}" "${PYTHON}" "${REPO_DIR}/orchestration/online_quote_controller.py" \
  --contract "${CONTRACT_PATH}" \
  --mode "${CONTRACT_MODE}" --run-id "${RUN_ID}" \
  --output "${SIDECAR_OUTPUT}" --runtime-pool-journal "${POOL_JOURNAL}" \
  --semantic-journal "${SEMANTIC_JOURNAL}" --generation-beacon "${GENERATION_BEACON}" \
  --timeout-s "${TIMEOUT_S}" --control-interval-s "${CONTROL_INTERVAL_S}" \
  --serving-sample-interval-ms "${SERVING_SAMPLE_INTERVAL_MS}" \
  --transition-upper-s "${TRANSITION_UPPER_S}" \
  --quote-domain-profile "${QUOTE_DOMAIN_PROFILE}" \
  --minimum-component-budget-gib "${MIN_COMPONENT_BUDGET_GIB}" \
  "${RECOVERY_CALIBRATION_ARGS[@]}" \
  "${SEMANTIC_INPUT_ARGS[@]}" \
  "${SIDECAR_PL_ARGS[@]}" \
  "${SIDECAR_CMM_ARGS[@]}" >"${SIDECAR_LOG}" 2>&1 &
SIDECAR_PID=$!

CONTROLLER_PID=""
if [[ "${GMM_ACTUATION}" == "1" ]]; then
  "${CONTROL_PREFIX[@]}" "${PYTHON}" "${REPO_DIR}/orchestration/online_budget_controller.py" \
  --contract "${CONTRACT_PATH}" \
  --mode "${CONTRACT_MODE}" --run-id "${RUN_ID}" \
  --sidecar-output "${SIDECAR_OUTPUT}" \
  --semantic-journal "${SEMANTIC_JOURNAL}" --generation-beacon "${GENERATION_BEACON}" \
  --runtime-pool-journal "${POOL_JOURNAL}" --output "${CONTROLLER_OUTPUT}" \
  --arm "${GMM_ARM}" --required-stable-cuts "${REQUIRED_STABLE_CUTS}" \
  --minimum-dwell-seconds "${MIN_DWELL_S}" \
  --maximum-evidence-gap-seconds "${MAXIMUM_EVIDENCE_GAP_S}" \
  --maximum-semantic-action-lease-seconds "${SEMANTIC_ACTION_LEASE_S}" \
  --transition-mean-seconds 0.05 \
  --action-projection CONFIDENCE_BOUNDED_BYTE_PROBE \
  --full-action-rule OS_SANCTIONED_SEMANTIC_PARETO_DESCENT \
  "${CONTROLLER_PL_ARGS[@]}" \
  "${PROBE_ARGS[@]}" \
  --minimum-component-budget-gib "${MIN_COMPONENT_BUDGET_GIB}" \
  --infeasible-binding-backoff-s "${INFEASIBLE_BINDING_BACKOFF_S}" \
  --infeasible-binding-progress-retry-s "${INFEASIBLE_BINDING_PROGRESS_RETRY_S}" \
  --infeasible-binding-progress-retry-completions "${INFEASIBLE_BINDING_PROGRESS_RETRY_COMPLETIONS}" \
  --maximum-actions 0 --workload-result "${WORKLOAD_RESULT}" \
  --timeout-s "${TIMEOUT_S}" --poll-interval-s "${CONTROLLER_POLL_INTERVAL_S}" \
  --control-interval-s "${CONTROL_INTERVAL_S}" \
  "${SEMANTIC_INPUT_ARGS[@]}" \
  >"${CONTROLLER_LOG}" 2>&1 &
  CONTROLLER_PID=$!
else
  "${PYTHON}" - "${CONTROLLER_OUTPUT}" "${RUN_ID}" "${POOL_JOURNAL}" <<'PY'
import json, sys
from pathlib import Path

pool = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
Path(sys.argv[1]).write_text(json.dumps({
    "schema_version": "gmm.fixed-budget-ablation.v1",
    "run_id": sys.argv[2],
    "status": "GMM_ACTUATION_DISABLED",
    "valid": True,
    "initial_component_budgets": pool.get("component_budgets", {}),
    "budget_action_count": 0,
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
fi

"${TELEMETRY_PREFIX[@]}" "${PYTHON}" "${REPO_DIR}/orchestration/telemetry.py" \
  --output "${TELEMETRY_OUTPUT}" \
  --pool-journal "${POOL_JOURNAL}" \
  --parent-ipc "${PARENT_IPC}" --child-ipc "${CHILD_IPC}" \
  --parent-port "${PARENT_PORT}" --child-port "${CHILD_PORT}" \
  --parent-log "${SERVER_LOG_ROOT}/${PARENT_ID}.server.log" \
  --child-log "${SERVER_LOG_ROOT}/${CHILD_ID}.server.log" \
  --interval-s "${TELEMETRY_INTERVAL_S}" \
  --metrics-interval-s "${METRICS_INTERVAL_S}" \
  --metrics-timeout-s "${METRICS_TIMEOUT_S}" >"${RUNTIME_ROOT}/telemetry.log" 2>&1 &
TELEMETRY_PID=$!

terminate_workload() {
  local pgid="${WORKLOAD_PGID:-}"
  local -a workload_groups=()
  local pid candidate_pgid command
  [[ -n "${pgid}" ]] && workload_groups+=("${pgid}")
  # ``opencode_agent_team.launch`` intentionally gives the CLI another
  # session.  Find only descendants carrying this exact logical run id; this
  # closes the gap if the launcher exits before it can relay the signal.
  while read -r pid candidate_pgid command; do
    [[ -n "${pid}" && -n "${candidate_pgid}" ]] || continue
    if [[ "${command}" == *"opencode_agent_team.cli"*"${RUN_ID}"* \
       || "${command}" == *"opencode_agent_team.launch"*"${RUN_ID}"* ]]; then
      workload_groups+=("${candidate_pgid}")
    fi
  done < <(ps -eo pid=,pgid=,args= 2>/dev/null || true)
  [[ "${#workload_groups[@]}" -gt 0 ]] || return 0
  mapfile -t workload_groups < <(printf '%s\n' "${workload_groups[@]}" | awk '/^[0-9]+$/ && $1 > 1' | sort -un)
  # The launcher has a Python supervisor, a CLI child, and Docker helpers in
  # one process group.  The Python launcher handles SIGINT by relaying it to
  # the runner's separately-created process group; SIGTERM would terminate
  # the launcher before that relay and orphan the CLI/containers.  Use the
  # cooperative path first, then bounded escalation scoped to this run.
  for pgid in "${workload_groups[@]}"; do
    kill -INT -- "-${pgid}" 2>/dev/null || true
  done
  for _ in $(seq 1 100); do
    local any_alive=0
    for pgid in "${workload_groups[@]}"; do
      kill -0 -- "-${pgid}" 2>/dev/null && any_alive=1
    done
    if [[ "${any_alive}" == "0" ]]; then
      return 0
    fi
    sleep 0.1
  done
  for pgid in "${workload_groups[@]}"; do
    kill -TERM -- "-${pgid}" 2>/dev/null || true
  done
  for _ in $(seq 1 30); do
    local any_alive=0
    for pgid in "${workload_groups[@]}"; do
      kill -0 -- "-${pgid}" 2>/dev/null && any_alive=1
    done
    if [[ "${any_alive}" == "0" ]]; then
      return 0
    fi
    sleep 0.1
  done
  for pgid in "${workload_groups[@]}"; do
    kill -KILL -- "-${pgid}" 2>/dev/null || true
  done
}

cleanup() {
  terminate_workload
  [[ -z "${CONTROLLER_PID}" ]] || kill "${CONTROLLER_PID}" 2>/dev/null || true
  kill "${SIDECAR_PID}" "${TELEMETRY_PID}" 2>/dev/null || true
  [[ -z "${CONTROLLER_PID}" ]] || wait "${CONTROLLER_PID}" 2>/dev/null || true
  wait "${SIDECAR_PID}" "${TELEMETRY_PID}" 2>/dev/null || true
  # A client-side docker timeout can happen after the daemon has created the
  # named sleep container but before the Python task records ``started``.
  # Reap only this logical run's containers; never sweep the shared daemon.
  if command -v docker >/dev/null 2>&1; then
    docker ps -q --filter "label=opencode-sweep-id=${RUN_ID}" \
      | xargs -r docker rm -f >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "${RUN_WORKLOAD:-1}" != "1" ]]; then
  echo "[ours] controller-only mode; workload can attach using:"
  [[ "${AMS_ENABLE}" == "0" ]] || echo "OPENCODE_AME_ONLINE_SEMANTIC_PUBLISHER_CONFIG=${PUBLISHER_CONFIG}"
  set +e
  wait "${CONTROLLER_PID:-${SIDECAR_PID}}"
  status=$?
  set -e
  trap - EXIT
  exit "${status}"
fi

# Give the workload its own process group.  The launcher creates a Python
# supervisor and a CLI descendant; killing only the shell PID on fail-close
# leaves those descendants running against a dead controller.
# A controller/workload runtime is one atomic experiment.  Do not let the
# multi-RPS-capable workload helper append finite-RPS cases under this same
# controller; launch a fresh wrapper/controller for every RPS instead.
WORKLOAD_LAUNCHER_SNAPSHOT_ROOT="${RUNTIME_ROOT}/workload-launcher-snapshot"
WORKLOAD_MULTI_LAUNCHER_SOURCE="${WORKLOAD_MULTI_LAUNCHER_SOURCE:-${REPO_DIR}/agent_playground/opencode-agent-team/scripts/run_multiple_ours_test.sh}"
WORKLOAD_SWE_LAUNCHER_SOURCE="${WORKLOAD_SWE_LAUNCHER_SOURCE:-${REPO_DIR}/agent_playground/opencode-agent-team/scripts/run_swebench_lite.sh}"
mkdir -p "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}"
install -m 0444 \
  "${WORKLOAD_MULTI_LAUNCHER_SOURCE}" \
  "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_multiple_ours_test.snapshot.sh"
install -m 0444 \
  "${WORKLOAD_SWE_LAUNCHER_SOURCE}" \
  "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_swebench_lite.snapshot.sh"
bash -n "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_multiple_ours_test.snapshot.sh"
bash -n "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_swebench_lite.snapshot.sh"
(
  cd "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}"
  sha256sum run_multiple_ours_test.snapshot.sh run_swebench_lite.snapshot.sh >SHA256SUMS
)
echo "[ours] frozen workload launchers=${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}"
cat "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/SHA256SUMS"
set +e
if [[ -n "${WORKLOAD_TASK_RPS}" ]]; then
  WORKLOAD_RPS_ENV=(RUN_UNLIMITED=0 TASK_RPS_LIST="${WORKLOAD_TASK_RPS}")
else
  WORKLOAD_RPS_ENV=(RUN_UNLIMITED=1 TASK_RPS_LIST="")
fi
env \
  "AME_ADMISSION_REPORT=${ADMISSION_REPORT}" \
  "OPENCODE_RUNTIME_DIR=${RUNTIME_ROOT}" \
  "OPENCODE_CONTAINER_RUN_ID=${RUN_ID}" \
  "OPENCODE_CONTAINER_SWEEP_ID=${RUN_ID}" \
  "OPENCODE_PROJECT_DIR_OVERRIDE=${REPO_DIR}/agent_playground/opencode-agent-team" \
  "OPENCODE_SCENE_DIR_OVERRIDE=${REPO_DIR}/agent_playground/opencode-agent-team" \
  "OPENCODE_SWEBENCH_LAUNCHER=${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_swebench_lite.snapshot.sh" \
  "OPENCODE_DOCKER_CPUSET=${ACTIVE_DOCKER_CPUSET}" \
  "OPENCODE_INNER_CPUSET=${ACTIVE_WORKLOAD_CPUSET}" \
  "OPENCODE_JSC_MAX_HEAP_BYTES=${OPENCODE_JSC_MAX_HEAP_BYTES:-}" \
  "OPENCODE_JSC_LARGE_HEAP_BYTES=${OPENCODE_JSC_LARGE_HEAP_BYTES:-}" \
  "OPENCODE_MOCK_TOOLS=${OPENCODE_MOCK_TOOLS:-0}" \
  "OPENCODE_MOCK_TOOL_DELAY_S=${OPENCODE_MOCK_TOOL_DELAY_S:-0.2}" \
  "OPENCODE_AMS_ENABLE=${AMS_ENABLE}" \
  "PARENT_PORT=${PARENT_PORT}" \
  "CHILD_PORT=${CHILD_PORT}" \
  "PARENT_MODEL=${PARENT_MODEL}" \
  "CHILD_MODEL=${CHILD_MODEL}" \
  "FAISS_PYTHON=${FAISS_PYTHON:-}" \
  "SGLANG_PYTHON=${SGLANG_PYTHON:-}" \
  "MODE=${WORKLOAD_MODE}" \
  "ENGINE_CONFIG=${ENGINE_CONFIG}" \
  "AME_POOL_INITIALIZER=${AME_POOL_INITIALIZER}" \
  "${WORKLOAD_RPS_ENV[@]}" \
  "WORKERS=${WORKERS:-100}" \
  "WORKLOAD_LIMIT=${WORKLOAD_LIMIT}" \
  "OUTPUT_PREFIX=${OUTPUT_PREFIX:-${WORKLOAD_NAME_PREFIX}-${PARENT_MODEL_TAG}-${CHILD_MODEL_TAG}}" \
  "OUTPUT_ROOT=${WORKLOAD_OUTPUT_ROOT}" \
  "${WORKLOAD_PREFIX[@]}" setsid bash "${WORKLOAD_LAUNCHER_SNAPSHOT_ROOT}/run_multiple_ours_test.snapshot.sh" &
  WORKLOAD_PID=$!
  WORKLOAD_PGID="$(ps -o pgid= -p "${WORKLOAD_PID}" | tr -d ' ')"
WORKLOAD_STATUS=0
last_engine_health_check=0
parent_health_failures=0
child_health_failures=0
engine_endpoint_healthy() {
  local port="$1"
  if ! command -v curl >/dev/null 2>&1; then
    return 0
  fi
  # /health is the stable SGLang liveness endpoint.  Older builds expose
  # /get_model_info instead, so retain that as a compatibility fallback.
  curl -fsS --max-time 1 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 \
    || curl -fsS --max-time 1 "http://127.0.0.1:${port}/get_model_info" >/dev/null 2>&1
}
while kill -0 "${WORKLOAD_PID}" 2>/dev/null; do
  if [[ -n "${CONTROLLER_PID}" ]] && ! kill -0 "${CONTROLLER_PID}" 2>/dev/null; then
    echo "[ours] controller exited while workload was active; failing closed" >&2
    WORKLOAD_STATUS=3
    terminate_workload
    break
  fi
  if ! kill -0 "${SIDECAR_PID}" 2>/dev/null; then
    echo "[ours] quote sidecar exited while workload was active; failing closed" >&2
    WORKLOAD_STATUS=3
    terminate_workload
    break
  fi
  if ! kill -0 "${TELEMETRY_PID}" 2>/dev/null; then
    echo "[ours] telemetry collector exited; continuing workload without telemetry" >&2
    TELEMETRY_PID=""
  fi
  now_monotonic="$(date +%s)"
  if (( ENGINE_HEALTH_INTERVAL_S > 0 \
     && now_monotonic - last_engine_health_check >= ENGINE_HEALTH_INTERVAL_S )); then
    last_engine_health_check="${now_monotonic}"
    if engine_endpoint_healthy "${PARENT_PORT}"; then
      parent_health_failures=0
    else
      parent_health_failures=$((parent_health_failures + 1))
    fi
    if engine_endpoint_healthy "${CHILD_PORT}"; then
      child_health_failures=0
    else
      child_health_failures=$((child_health_failures + 1))
    fi
    if (( parent_health_failures >= ENGINE_HEALTH_FAILURE_TOLERANCE \
       || child_health_failures >= ENGINE_HEALTH_FAILURE_TOLERANCE )); then
      echo "[ours] inference engine health check failed " \
        "(parent=${parent_health_failures}, child=${child_health_failures}); failing closed" >&2
      WORKLOAD_STATUS=4
      terminate_workload
      break
    fi
  fi
  sleep 1
done
workload_exit=0
wait "${WORKLOAD_PID}" 2>/dev/null || workload_exit=$?
if [[ "${WORKLOAD_STATUS}" == "0" && "${workload_exit:-0}" != "0" ]]; then
  WORKLOAD_STATUS="${workload_exit}"
fi
set -e
"${PYTHON}" - "${WORKLOAD_RESULT}" "${WORKLOAD_STATUS}" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
status = int(sys.argv[2])
path.write_text(json.dumps({"valid": status == 0, "workload_exit_code": status}) + "\n")
PY
if [[ -n "${CONTROLLER_PID}" ]]; then
  for _ in $(seq 1 100); do
    kill -0 "${CONTROLLER_PID}" 2>/dev/null || break
    sleep 0.1
  done
  kill "${CONTROLLER_PID}" 2>/dev/null || true
fi
kill "${SIDECAR_PID}" "${TELEMETRY_PID:-}" 2>/dev/null || true
if [[ -n "${WORKLOAD_PGID:-}" ]]; then
  kill -- "-${WORKLOAD_PGID}" 2>/dev/null || true
fi
[[ -z "${CONTROLLER_PID}" ]] || wait "${CONTROLLER_PID}" 2>/dev/null || true
wait "${SIDECAR_PID}" "${TELEMETRY_PID:-}" 2>/dev/null || true
trap - EXIT
echo "[ours] controller output: ${CONTROLLER_OUTPUT}"
echo "[ours] quote sidecar: ${SIDECAR_OUTPUT}"
echo "[ours] telemetry output: ${TELEMETRY_OUTPUT}"
exit "${WORKLOAD_STATUS}"
