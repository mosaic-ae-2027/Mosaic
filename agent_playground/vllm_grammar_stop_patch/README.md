# vllm_grammar_stop_patch

`vllm_grammar_stop_patch` is a small vLLM plugin that patches a few structured-output edge cases used by replay and evaluation workloads.

It was written for environments where constrained decoding must stop exactly when the grammar is satisfied, and where continuum-style metadata or completions sub-request IDs can otherwise trigger runtime errors.

## What This Patch Does

### 1. Stop generation as soon as the grammar is complete

In some vLLM structured-output flows, generation may continue until EOS or `max_tokens` even after the grammar has already accepted the full output.

This patch hooks vLLM's scheduler `check_stop()` and adds a `grammar.is_terminated()` check. When the grammar is fully satisfied, the request is marked as `FINISHED_STOPPED` immediately.

This is especially useful for:

- exact-match replay with regex or EBNF constraints
- workloads that use a large `max_tokens` safety margin
- avoiding an extra token after the target output has already been produced

### 2. Fix continuum `ToolCallEstimator` failures for replay or non-function-calling requests

For continuum builds, the patch also hardens `ToolCallEstimator` so it does not fail when:

- the latest history entry has no `func_call`
- replay requests rely on client-provided `this_func_call`
- the server-side parser cannot recover a function call from the generated text

This avoids `KeyError` and related assertion failures in mixed replay / non-FC workloads.

### 3. Fix continuum grammar bitmask errors for completions sub-requests

For continuum builds, the patch also guards `GPUModelRunner.apply_grammar_bitmask()` when `structured_output_request_ids` contains completions-style sub-request IDs that are not present in the worker's current batch.

Without this fix, vLLM can raise a `KeyError`. The patch filters missing IDs and trims the bitmask rows accordingly.

## Compatibility

- vLLM `v0.10.2` (continuum)
- vLLM `v0.16+`
- Python `>=3.9`

The package currently depends on `xgrammar==0.1.29`.

## Installation

Install the plugin into the same Python environment used to start vLLM:

```bash
pip install -e /opt/mosaic-ae/Mosaic/agent_playground/vllm_grammar_stop_patch
```

If you are already in the repository root, this also works:

```bash
pip install -e agent_playground/vllm_grammar_stop_patch
```

## How It Is Loaded

No manual import is required.

The package registers a `vllm.general_plugins` entry point:

```toml
[project.entry-points."vllm.general_plugins"]
grammar_stop = "vllm_grammar_stop_patch:apply_patch"
```

That means vLLM loads the patch automatically when the package is installed in the active environment, including the main process, engine core, and worker processes.

## Recommended vLLM Startup

For structured output / replay workloads, use the XGrammar backend when starting vLLM:

```bash
vllm serve <your-model> --guided-decoding-backend xgrammar
```

or:

```bash
vllm serve <your-model> --structured-outputs-config '{"backend": "xgrammar"}'
```

## Verifying That the Patch Is Active

When vLLM starts, you should see log messages similar to:

- `patched check_stop for grammar auto-stop`
- `patched ToolCallEstimator for replay`
- `patched GPUModelRunner.apply_grammar_bitmask for completions API compatibility`

On non-continuum builds, only the grammar auto-stop patch is expected to apply.

## Notes

- The plugin is intentionally lightweight and only monkey-patches the specific vLLM functions needed for these behaviors.
- If a continuum-only module is not present, those optional patches are skipped silently.
