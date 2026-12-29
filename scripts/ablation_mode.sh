# Resolve the paper's three orthogonal mechanism switches. Callers map the
# booleans to workload-specific policy names; thin CMM adapters and a shadow
# GMM remain when needed for a runnable, observable fixed-budget experiment.
# AMS -> CMM: compare NO_GMM with NO_AMS_NO_GMM.
# AMS -> GMM: compare NO_CMM with NO_AMS_NO_CMM.
resolve_ablation_mode() {
  local mode="$1"
  case "${mode}" in
    FULL|NO_AMS|NO_GMM|NO_CMM|NO_AMS_NO_GMM|NO_AMS_NO_CMM|NO_GMM_NO_CMM|NO_AMS_NO_GMM_NO_CMM) ;;
    CUSTOM) return 0 ;;
    *)
      echo "EXPERIMENT_MODE must be FULL, NO_AMS, NO_GMM, NO_CMM, NO_AMS_NO_GMM, NO_AMS_NO_CMM, NO_GMM_NO_CMM, NO_AMS_NO_GMM_NO_CMM, or CUSTOM" >&2
      return 2
      ;;
  esac

  ABLATION_AMS_ENABLE=1
  ABLATION_GMM_ACTUATION=1
  ABLATION_CMM_ENABLE=1
  if [[ "${mode}" == *NO_AMS* ]]; then
    ABLATION_AMS_ENABLE=0
  fi
  if [[ "${mode}" == *NO_GMM* ]]; then
    ABLATION_GMM_ACTUATION=0
  fi
  if [[ "${mode}" == *NO_CMM* ]]; then
    ABLATION_CMM_ENABLE=0
  fi
}
