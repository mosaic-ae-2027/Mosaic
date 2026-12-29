"""
vLLM plugin: patches for structured output grammar auto-stop and continuum
compatibility.

Compatible with vLLM v0.10.2 (continuum) and v0.16+.

Install:
    pip install -e agent_playground/vllm_grammar_stop_patch/

The plugin is automatically loaded by vLLM's plugin system (vllm.general_plugins
entry point) in ALL processes (main, engine core, workers).

Patches applied:
    1. check_stop(): adds grammar.is_terminated() check — stops generation
       immediately when the grammar is fully satisfied.
    2. (continuum only) ToolCallEstimator: fixes KeyError / AssertionError for
       non-FC / replay requests.
    3. (continuum only) apply_grammar_bitmask: fixes KeyError when completions API
       sub-request IDs are missing from the worker's input batch.
"""

import inspect
import logging

logger = logging.getLogger(__name__)


def apply_patch():
    try:
        _patch_grammar_stop()
    except Exception:
        logger.warning(
            "vllm_grammar_stop_patch: failed to apply grammar auto-stop.",
            exc_info=True,
        )
    try:
        _patch_continuum_estimator()
    except Exception:
        # Not an error — this module only exists in continuum builds.
        pass
    try:
        _patch_continuum_bitmask()
    except Exception:
        # Not an error — only needed for continuum completions API + structured output.
        pass


def _patch_grammar_stop():
    from vllm.v1.core.sched import utils as sched_utils
    from vllm.v1.core.sched import scheduler as sched_module
    from vllm.v1.request import RequestStatus

    _original_check_stop = sched_utils.check_stop

    # v0.10.2: check_stop(request, max_model_len, pooler_output=None)
    # v0.16+:  check_stop(request, max_model_len)
    _has_pooler_arg = "pooler_output" in inspect.signature(_original_check_stop).parameters

    def _grammar_terminated(request) -> bool:
        if not request.use_structured_output:
            return False
        so_req = request.structured_output_request
        if so_req is None or so_req.grammar is None:
            return False
        return so_req.grammar.is_terminated()

    if _has_pooler_arg:
        def check_stop_patched(request, max_model_len, pooler_output=None):
            if _original_check_stop(request, max_model_len, pooler_output):
                return True
            if _grammar_terminated(request):
                request.status = RequestStatus.FINISHED_STOPPED
                return True
            return False
    else:
        def check_stop_patched(request, max_model_len):
            if _original_check_stop(request, max_model_len):
                return True
            if _grammar_terminated(request):
                request.status = RequestStatus.FINISHED_STOPPED
                return True
            return False

    # Replace in the utils module AND in the scheduler module.
    # The scheduler does `from vllm.v1.core.sched.utils import check_stop`
    # which creates a local name binding — we must patch that too.
    sched_utils.check_stop = check_stop_patched
    sched_module.check_stop = check_stop_patched

    version_hint = "v0.10.x" if _has_pooler_arg else "v0.16+"
    logger.info(
        "vllm_grammar_stop_patch: patched check_stop for grammar auto-stop "
        "(detected %s signature).", version_hint,
    )


def _patch_continuum_estimator():
    """Fix continuum's ToolCallEstimator for non-FC / replay requests:
    1. request_arrives: guard against missing func_call in history.
    2. request_finished: use client-provided this_func_call as fallback
       when the server-side parser can't extract a func call."""
    from vllm.v1.core.estimate_with_func import ToolCallEstimator

    _original_request_arrives = ToolCallEstimator.request_arrives
    _original_request_finished = ToolCallEstimator.request_finished

    def request_arrives_patched(self, request):
        if request.job_id not in self.job_to_history:
            return _original_request_arrives(self, request)
        # Guard against missing func_call in the last history entry
        last_entry = self.job_to_history[request.job_id][-1]
        if "func_call" not in last_entry:
            self.job_to_history[request.job_id].append(
                {"arrival_time": request.arrival_time}
            )
            return
        return _original_request_arrives(self, request)

    def request_finished_patched(self, request):
        # Save the client-provided this_func_call before the original
        # request_finished overwrites it with the parser result.
        client_func_call = getattr(request, "this_func_call", None)
        _original_request_finished(self, request)
        # If the parser couldn't extract a func call, fall back to
        # the value the client sent via vllm_xargs.this_func_call.
        if request.this_func_call is None and client_func_call is not None:
            request.this_func_call = client_func_call
            # Also fix the history entry that request_finished just wrote
            if (request.job_id in self.job_to_history
                    and self.job_to_history[request.job_id]):
                last = self.job_to_history[request.job_id][-1]
                if "func_call" in last and last["func_call"] is None:
                    last["func_call"] = client_func_call

    ToolCallEstimator.request_arrives = request_arrives_patched
    ToolCallEstimator.request_finished = request_finished_patched

    logger.info("vllm_grammar_stop_patch: patched ToolCallEstimator for replay.")


def _patch_continuum_bitmask():
    """Fix KeyError in apply_grammar_bitmask when completions API sub-request
    IDs (e.g. cmpl-{uuid}-0) are in structured_output_request_ids but not in
    the worker's input_batch.req_id_to_index."""
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    _original_apply = GPUModelRunner.apply_grammar_bitmask

    def apply_grammar_bitmask_patched(self, scheduler_output, logits):
        sori = scheduler_output.structured_output_request_ids
        if sori and hasattr(self, "input_batch") and self.input_batch is not None:
            batch_ids = self.input_batch.req_id_to_index
            missing = [k for k in sori if k not in batch_ids]
            if missing:
                # Filter out request IDs not in the worker's batch to avoid KeyError.
                # Also trim the grammar bitmask rows to match.
                filtered = {k: v for k, v in sori.items() if k not in missing}
                scheduler_output.structured_output_request_ids = filtered
                bitmask = scheduler_output.grammar_bitmask
                if bitmask is not None and len(filtered) < len(sori):
                    # Recompute which bitmask rows to keep: the bitmask is ordered
                    # by the original structured_output_request_ids iteration order.
                    keep = [i for i, k in enumerate(
                        sorted(sori.items(), key=lambda x: x[1])
                    ) if k[0] not in missing]
                    if keep and len(keep) < bitmask.shape[0]:
                        scheduler_output.grammar_bitmask = bitmask[keep]
                    elif not keep:
                        scheduler_output.grammar_bitmask = None
                        return
        return _original_apply(self, scheduler_output, logits)

    GPUModelRunner.apply_grammar_bitmask = apply_grammar_bitmask_patched

    logger.info(
        "vllm_grammar_stop_patch: patched GPUModelRunner.apply_grammar_bitmask "
        "for completions API compatibility."
    )
