# Audit: `1-cli_connect.sh` — KVCached Registration Support

**Date**: 2026-04-13
**Scope**: Extend InfUMA CLI script to support KVCached component registration alongside Faiss.

---

## Summary of Changes

| Step | Change | Lines Affected |
|------|--------|----------------|
| 1 | Fix header comment `FAISS_MIN_MEM` default 4GB → 2GB | Line 20 |
| 2 | Add KVCached environment variables & defaults (8 vars) | Lines 39-47 |
| 3 | Add `detect_kvcached_ipc_names()` and `select_kvcached_ipc_name()` | Lines 146-213 |
| 4 | Extract `_register_faiss()`, add `_register_kvcached()`, refactor `cmd_register` with `--type` dispatch | Lines 255-403 |
| 5 | ~~Add `cmd_register_kvcached` convenience subcommand~~ **Removed** — merged into `cmd_register --type kvcached` (see Revision 1) |
| 6 | Update `cmd_quickstart`: 3→4 steps, kvcached always on, `--no-kvcached` to skip, `--kv-*` options | Lines 517-630 |
| 7 | Add KVCached segment display to `cmd_status` via `kvctl list` | Lines 492-499 |
| 8 | Update header, usage text, main dispatch | Lines 1-13, 62-125, 641-650 |

## Behavioral Changes (Before → After)

### `register` command
- **Before**: Only registers Faiss components. `--name`, `--device-ids`, `--priority`, `--min-mem`, `--max-mem`.
- **After**: Registers Faiss or KVCached. New `--type faiss|kvcached` (default: faiss). When `--type kvcached`: requires `--backend`, supports `--tp-size`, `--ipc-name`. Auto-detects IPC name from `/dev/shm/` if `--ipc-name` not given. Prompts user if multiple segments found. Honors `KVCACHED_IPC_NAME` env var.

### `quickstart` command
- **Before**: 3 steps (start → register Faiss → rebalance).
- **After**: 4 steps (start → register Faiss → register KVCached → rebalance). KVCached registration always attempted; non-fatal if no segments found. `--no-kvcached` skips step 3. New `--kv-*` options for KVCached config.

### `status` command
- **Before**: Shows Faiss GPU pools only.
- **After**: Also shows KVCached segments via `kvctl list`.

### ~~New command: `register-kvcached`~~ (Removed in Revision 1)
- Was a shortcut for `register --type kvcached`. Removed because `cmd_register` now correctly applies all KVCached defaults including `KVCACHED_IPC_NAME`, making the shortcut a pure duplicate.

## CLI Invocation Correctness

Cross-referenced with `infuma/infuma/cli/main.py:component_register` signature:

| Script Flag | Python CLI Flag | Match |
|-------------|----------------|-------|
| `--type faiss` | `--type -t` | OK |
| `--type kvcached` | `--type -t` | OK |
| `--priority` | `--priority -p` | OK |
| `--min-mem` | `--min-mem` | OK |
| `--max-mem` | `--max-mem` | OK |
| `--device-ids` | `--device-ids` | OK |
| `--backend` | `--backend` | OK |
| `--tp-size` | `--tp-size` | OK |
| `--ipc-name` | `--ipc-name` | OK |
| `--socket` | `--socket -s` | OK |

## Auto-Detection Logic Validation

The `detect_kvcached_ipc_names()` function mirrors `kvcached/kvcached/cli/kvtop.py:_detect_kvcache_ipc_names()`:

| Aspect | kvtop.py | Shell script | Match |
|--------|----------|-------------|-------|
| Scan directory | `/dev/shm/` (`SHM_DIR`) | `/dev/shm/` | OK |
| Name filter | All files | `kvcached_*` glob | OK (shell more specific) |
| Skip hotness_ctrl | Via size check | Explicit `*_hotness_ctrl` skip | OK |
| Skip serving_info | Via size check | Explicit `*serving_info*` skip | OK |
| Size filter | `MemInfoStruct.SHM_SIZE` (24 bytes) | `stat -c%s == 24` | OK |
| Sort | `sorted()` | `sort` | OK |

## Verification Results

| Check | Result |
|-------|--------|
| `bash -n` syntax check | PASS |
| `--help` output | PASS (shows all commands and options) |
| `register --type` dispatch | PASS (faiss default, kvcached validated) |
| `register --type kvcached` honors `KVCACHED_IPC_NAME` | PASS |
| `quickstart` 4-step flow | PASS |
| `--no-kvcached` flag | PASS |
| `status` kvcached section | PASS |
| No residual `cmd_register_kvcached` / `register-kvcached` references | PASS |
| shellcheck | N/A (not installed on system) |

## Deviations from Plan

None. All steps implemented as planned.

---

## Revision 1: Remove redundant `register-kvcached` command (2026-04-13)

**Motivation**: The `register-kvcached` command was a pure duplicate of `register --type kvcached`, except it correctly picked up the `KVCACHED_IPC_NAME` environment variable while `cmd_register` did not. This was a bug — `cmd_register`'s kvcached branch was missing `: "${ipc_name:=$KVCACHED_IPC_NAME}"`.

**Changes**:

| Change | Detail |
|--------|--------|
| Bug fix | Added `: "${ipc_name:=$KVCACHED_IPC_NAME}"` to `cmd_register`'s kvcached else-branch (line 395) |
| Delete `cmd_register_kvcached()` | Removed 34-line function that was now a pure duplicate |
| Remove dispatch entry | Removed `register-kvcached)` case from main dispatch |
| Update usage/header | Removed `register-kvcached` from command list and help text; deleted `Options for 'register-kvcached':` section |

**Impact**: Commands reduced from 7 to 6. Net deletion of ~38 lines. No functionality change — `register --type kvcached` is the canonical path. `_register_kvcached` helper preserved (used by `cmd_register` and `cmd_quickstart`).

---

## Revision 2: Faiss SHM detection, multi-GPU budget write, state validation, logger (2026-04-13)

**Motivation**: Faiss registration blindly assumed SHM files exist without detection/validation, unlike KVCached. When the Faiss server was not running, the quickstart succeeded silently but produced continuous "State channel not connected" error spam from `ResourceMonitor`. Additionally, multi-GPU `set_memory_budget()` only wrote to device 0's SHM (the IPC backend maps only `device_ids[0]`), and InfUMA daemon lacked centralized logging configuration (bare `logging.getLogger(__name__)` with no handler).

### Shell script changes (`1-cli_connect.sh`)

| Change | Detail |
|--------|--------|
| Add `detect_faiss_meminfo_shms()` | Scans `/dev/shm/faiss_gpu_pool_meminfo_*` for 24-byte files, extracts device IDs. Parallel to `detect_kvcached_ipc_names()`. Placed after `select_kvcached_ipc_name()`. |
| `_register_faiss()` SHM auto-detect | Calls `detect_faiss_meminfo_shms`. If all requested device IDs have SHM, uses them as-is. If any are missing, falls back to auto-detected devices with `_warn`. Returns 1 only if no SHM files exist at all. |
| `cmd_quickstart` graceful failure | Faiss registration step wrapped in `if ! _register_faiss ...; then _warn ...`, matching KVCached's non-fatal pattern. |

### Python changes

| Change | File | Detail |
|--------|------|--------|
| `is_state_connected()` | `infuma/ipc/shm.py` | New method on `SharedMemoryBackend`: returns `self._state_mmap is not None` |
| `is_state_connected()` | `infuma/ipc/composite.py` | Delegates to `self._shm_backend.is_state_connected()` |
| State channel validation | `infuma/connectors/faiss_connector.py` | `initialize()` raises `ConnectorError` if `is_state_connected()` is False after `connect()`. Fail-fast instead of silent degradation. |
| Multi-GPU `set_memory_budget()` | `infuma/connectors/faiss_connector.py` | Writes `total_size` to ALL device SHMs in one pass. Device 0 uses IPC backend mmap fast path; remaining devices use direct SHM writes. Convergence polling on device 0 as representative. |
| Delete `FaissConnector.create()` | `infuma/connectors/faiss_connector.py` | Removed dead code factory method (never called from CLI/RPC). Updated class docstring. |
| Delete factory tests | `infuma/tests/test_faiss_meminfo.py` | Removed `test_faiss_connector_create_single_gpu_uses_shm` and `test_faiss_connector_create_multi_gpu_uses_composite`. |
| Update docstring | `infuma/manager.py` | Removed `FaissConnector.create()` reference, updated multi-GPU example to use `ShmIpcConfig`. |
| Centralized logging | `infuma/logging.py` (new) | `setup_infuma_logging(level)` configures `infuma` root logger with Faiss-format output: `"%(asctime)s BOLD_LEVEL [%(name)s] %(message)s"`. |
| Wire logging | `infuma/server/daemon.py` | Calls `setup_infuma_logging()` in `start()`. Replaced `print()` with `logger.info()`. |
| Wire logging | `infuma/cli/main.py` | Calls `setup_infuma_logging()` in `daemon_start` before creating daemon. |

### Dead code analysis

| Item | Justification for removal |
|------|--------------------------|
| `FaissConnector.create()` | Never called in production. CLI constructs `ShmIpcConfig` directly (main.py:153-160). Factory's `CompositeIpcConfig` path is premature — Faiss control plane is budget-only (SHM writes), no socket protocol. |
| 2 factory tests | Tested only the deleted factory. No production coverage value. |

### Multi-GPU correctness

- **Before**: `set_memory_budget()` primary path wrote only device 0's SHM via IPC backend. Fallback path (on failure) wrote all devices. Multi-GPU devices 1+ never saw budget changes unless primary path failed.
- **After**: Single loop writes ALL device SHMs. Device 0 prefers mmap fast path, others use direct file writes. Convergence polling reads device 0 as representative.
- **Known limitation**: `get_memory_stats()` reads only device 0's state (acceptable since budgets are uniform across devices).

### Known limitations (out of scope)

- `SharedMemoryBackend.connect()` command channel creates a 32-byte SHM segment (`/faiss_gpu_pool_{uuid}`) that is never read by Faiss C++. Requires making command channel optional in `SharedMemoryBackend` — deeper refactor.
- Multi-GPU `get_memory_stats()` reads only device 0 as representative.

### Revision 2a: Fix Typer `--device-ids` multi-value passing (2026-04-13)

**Motivation**: Typer `Optional[List[int]]` options require one `--device-ids` flag per value (`--device-ids 2 --device-ids 3`), not space-separated (`--device-ids 2 3`). The latter causes Typer to interpret the second value as an unexpected positional argument. This was a latent bug that only surfaced when auto-detection yielded multiple devices.

| Change | Detail |
|--------|--------|
| Add `_device_ids_flags()` helper | Converts space-separated device IDs to repeated `--device-ids` flags: `_device_ids_flags "2 3"` → `--device-ids 2 --device-ids 3` |
| Fix `_register_faiss()` | `--device-ids $device_ids_spaced` → `$(_device_ids_flags "$device_ids_spaced")` |
| Fix `_register_kvcached()` | Same fix — latent bug existed here too |

### Verification

| Check | Result |
|-------|--------|
| `bash -n` syntax check | PASS |
| KVCached registration unaffected | PASS (same `_device_ids_flags` fix applied) |
| `FaissConnector.create()` references removed | PASS |
| Logging format matches Faiss convention | PASS |

---

## Revision 3: Fix kvcached memory info all-zeros (2026-04-13)

**Symptom**: `infuma memory summary` shows `0.00 GB` capacity and used for kvcached components while Faiss works correctly. Root cause: three bugs in the InfUMA IPC/connector layer combine to silently return zeroed `MemoryInfo`.

### Bug fixes

| Bug | Severity | File | Fix |
|-----|----------|------|-----|
| Missing state channel validation in `KVCachedConnector.initialize()` | CRITICAL | `infuma/connectors/kvcached_connector.py` | Added `is_state_connected()` check after `connect()`, matching `FaissConnector` pattern. Fails fast with descriptive error instead of silently returning zeros on every subsequent read. |
| `SharedMemoryBackend.disconnect()` unlinks externally-owned state SHM | CRITICAL | `infuma/ipc/shm.py` | Removed `shm_unlink` for state channel in `disconnect()`. State SHM is always externally produced (Faiss server / kvcached engine); InfUMA is a guest, not the owner. Command channel unlink preserved (InfUMA owns that segment). |
| Silent exception swallowing in `KVCachedConnector.get_memory_stats()` | HIGH | `infuma/connectors/kvcached_connector.py` | Bare `except Exception` replaced with `logger.warning(...)` + zero fallback. Failures now observable in daemon logs. |

### Logging additions

| File | Change |
|------|--------|
| `infuma/ipc/shm.py` | Added `logger`. State channel connection failures now logged at WARNING (previously appended to an unreturned local list). Removed dead `errors` list from `connect()`. |
| `infuma/ipc/composite.py` | Added `logger`. Connection failures logged at ERROR before raising. |
| `infuma/connectors/kvcached_connector.py` | Added `logger`. `get_memory_stats()` failures logged at WARNING. |

### Root cause analysis

`SharedMemoryBackend.connect()` silently swallows state channel failures (appends to a local `errors` list that is never returned or logged), then sets `_connected = True`. `CompositeBackend.connect()` sees no exception from the SHM backend. `KVCachedConnector.initialize()` had no `is_state_connected()` check (unlike `FaissConnector`), so it set `_initialized = True`. On every subsequent `get_memory_stats()` call, `SharedMemoryBackend` raised `IpcError("State channel not connected")`, caught by `KVCachedConnector`'s bare `except`, returning `MemoryInfo(0, 0, 0)`.

Additionally, `disconnect()` called `shm_unlink` on the state channel SHM when `state_shm_readonly=False`, destroying the kvcached-owned `/dev/shm/kvcached_*` segment. This broke kvcached's `RwLockedShm`-based `update_memory_usage()` and `check_and_get_resize_target()` after any InfUMA disconnect/reconnect cycle.

### Ripple effects

- `FaissConnector` also benefits from the `disconnect()` fix — previously had a latent bug where disconnect unlinked the Faiss server's MemInfo SHM, preventing re-registration without restarting the Faiss server.
- No behavioral change for components that already work (Faiss), since the state channel succeeds at connect time.

### Verification

| Check | Result |
|-------|--------|
| `test_faiss_meminfo.py` (7 tests) | PASS |
| `test_policy.py` (25 tests) | PASS |
| `disconnect()` does not unlink state SHM | PASS (code inspection + test pass) |
| `KVCachedConnector.initialize()` fails fast on missing SHM | PASS (code inspection) |
| Linter checks on all modified files | PASS |

---

## Revision 4: Fix `kvcached resize` stub and SHM cross-user write permissions (2026-04-13)

**Symptom**: `infuma kvcached resize kvcached-0-kvcached_SGLang_12345 10GB` prints "Would resize" and returns. `infuma memory summary` shows unchanged 34.52 GB capacity. The resize never executes.

### Root cause analysis

Two independent bugs:

1. **`kvcached resize` is a stub**: The CLI handler only prints `"Would resize {component} to {size}"` and returns. It never calls the `set_memory_budget` RPC. The canonical working path (`infuma memory set-budget`) has a full implementation (size parsing → RPC → `manager.set_component_budget()` → `connector.set_memory_budget()` → SHM write), but `kvcached resize` does not use it.

2. **SHM permissions block cross-user writes**: `init_kv_cache_limit()` creates the SHM via `posix_ipc.SharedMemory(..., mode=0o666)`, but the creating process's umask (root umask=022) reduces effective permissions to `0o644` (`rw-r--r--`). InfUMA (running as non-root user) falls back to read-only mode (Revision 3's EACCES fallback), so `set_memory_budget()` would raise `IpcError("State channel is read-only")` even if the CLI called it.

### Bug fixes

| Bug | Severity | File | Fix |
|-----|----------|------|-----|
| `kvcached resize` is a stub | CRITICAL | `infuma/cli/main.py` | Replaced stub with real implementation: delegates to `client.set_memory_budget()` RPC with same size parsing as `memory set-budget`. Removed unused `timeout_ms` parameter, added `socket_path` option. |
| SHM created with `0o644` (umask-reduced) | HIGH | `kvcached/cli/utils.py` | Added `os.chmod(shm_path, 0o666)` after `posix_ipc.SharedMemory` creation in `init_kv_cache_limit()`. Explicit chmod bypasses umask, ensuring cross-user write access for InfUMA budget control. |

### Write path validation

Full chain: `infuma kvcached resize` → `client.set_memory_budget()` → JSON-RPC → `manager.set_component_budget()` → `KVCachedConnector.set_memory_budget()` → `CompositeBackend.set_mem_info_field()` → `SharedMemoryBackend._write_state_field()` → mmap write + flush.

`_write_state_field()` guards:
- `if not self._state_mmap: raise IpcError("State channel not mapped")`
- `if self._state_readonly: raise IpcError("State channel is read-only")`
- Pack size validation before write

With 0o666 permissions, `SharedMemoryBackend.connect()` opens with `O_RDWR` → `_state_readonly = False` → write succeeds.

### Activation requirement

The kvcached SHM file is created once at engine startup (`MemInfoTracker.__init__()` → `init_kv_cache_limit()`). The chmod fix only takes effect on the next kvcached restart. For existing SHM files, manual `chmod 666 /dev/shm/kvcached_*` (as root) is needed. InfUMA daemon must also restart to re-open the SHM in RW mode.

### Verification

| Check | Result |
|-------|--------|
| `test_kvcached_meminfo_shm.py::test_kvcached_style_meminfo_shm_readable` | PASS |
| `test_kvcached_meminfo_shm.py::test_kvcached_set_budget_via_shm_write` | PASS (new) |
| `test_policy.py` (25 tests) | PASS |
| `kvcached_resize` source inspection (runtime) | PASS — delegates to `set_memory_budget` RPC |
| Linter checks on all modified files | PASS |
