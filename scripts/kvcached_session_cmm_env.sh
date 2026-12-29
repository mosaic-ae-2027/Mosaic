# Shared configuration for the paper's original session-aware LLM CMM.
#
# Source this file after KVCACHED_PATCH_FEATURES is selected.  AME/GMM launch
# scripts may add semantic-retention and dynamic-budget adapters afterwards,
# but must not silently disable this baseline admission/commit state machine.

export KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT="${KVCACHED_SGLANG_SCHEDULE_PREDICTED_OUTPUT:-true}"
export KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE="${KVCACHED_SGLANG_SCHEDULE_FUTURE_RESERVE:-true}"
export KVCACHED_SGLANG_SCHEDULE_REMAINING_DECAY="${KVCACHED_SGLANG_SCHEDULE_REMAINING_DECAY:-0.1}"
export KVCACHED_SGLANG_SCHEDULE_FUTURE_DISCOUNT="${KVCACHED_SGLANG_SCHEDULE_FUTURE_DISCOUNT:-0.5}"
export KVCACHED_SGLANG_SCHEDULE_EMA_ALPHA="${KVCACHED_SGLANG_SCHEDULE_EMA_ALPHA:-0.3}"
export KVCACHED_SGLANG_SCHEDULE_EMA_ALPHA_INTERVAL="${KVCACHED_SGLANG_SCHEDULE_EMA_ALPHA_INTERVAL:-0.3}"

export KVCACHED_SGLANG_SCHEDULE_AGING="${KVCACHED_SGLANG_SCHEDULE_AGING:-true}"
export KVCACHED_SGLANG_SCHEDULE_AGING_TAU="${KVCACHED_SGLANG_SCHEDULE_AGING_TAU:-300.0}"
export KVCACHED_SGLANG_SCHEDULE_AGING_GAMMA="${KVCACHED_SGLANG_SCHEDULE_AGING_GAMMA:-0.5}"
export KVCACHED_SGLANG_SCHEDULE_AGING_BETA="${KVCACHED_SGLANG_SCHEDULE_AGING_BETA:-0.5}"

# The continuation-aware admission controller is the sole session admission
# authority.  Native PrefillAdder acceptance is the physical commit point.
export KVCACHED_SGLANG_ADMISSION_ENABLE="${KVCACHED_SGLANG_ADMISSION_ENABLE:-true}"
# Completion events still reopen paused sessions immediately.  The periodic
# pass is only a fallback for aging, changed shared residency, and GMM budget
# updates; bounding it to once per second avoids repeatedly walking every
# session/radix ownership set in the SGLang scheduler hot loop.  Native
# PrefillAdder remains the physical safety/commit point during the bounded lag.
export KVCACHED_SGLANG_ADMISSION_PERIODIC_INTERVAL_S="${KVCACHED_SGLANG_ADMISSION_PERIODIC_INTERVAL_S:-2.0}"
# TP schedulers lower the interval above to a shared logical-step cadence.
# SGLang's scheduler idle loop is approximately 10 Hz; using the same value
# on every rank removes wall-clock-dependent admission decisions without any
# new collective in the inference hot path.
export KVCACHED_SGLANG_ADMISSION_LOGICAL_TICKS_PER_S="${KVCACHED_SGLANG_ADMISSION_LOGICAL_TICKS_PER_S:-10.0}"
export KVCACHED_SGLANG_ADMISSION_CONTROL_WARNING_S="${KVCACHED_SGLANG_ADMISSION_CONTROL_WARNING_S:-0.05}"
