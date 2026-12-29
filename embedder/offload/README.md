# embedder_offload

Runtime **patch** that adds **whole-embedder Model-D fp16 offload** to the Faiss
retrieval server's embedder (`multilingual-e5-large`, XLM-RoBERTa) — **without
editing any library source**. Enabled by an environment variable; installs
nothing when off.

## What it does (whole-unit offload, strategy S1)

The **entire embedder** (embeddings + all encoder layers + pooler) is either:
- **RESIDENT** — fully on GPU, normal fast fp16 inference; or
- **OFFLOADED** — fully on CPU: all its VRAM freed, computes on CPU (**Model D**).

Toggled as **one unit** (all-or-nothing), so there are **zero per-forward
GPU↔CPU crossings** — when offloaded, inputs, weights, and compute are all on CPU.

- **"Keep fp16" (strategy S1)** — the CPU-resident weights stay **fp16** (canonical
  storage). This host CPU (Xeon 8358P, no AVX512-FP16/BF16/AMX) has **no
  vectorized fp16 GEMM**, so when offloaded each encoder layer's forward
  transiently upcasts its weights into **one shared fp32 scratch** (f16c convert)
  and runs the GEMMs in fp32; non-GEMM ops (embedding lookup, LayerNorm) run
  fp16 on CPU natively. The stored/served dtype never changes.
- **Offload does NO D2H** — inference weights are static, so a persistent pinned
  CPU replica made once at load is always valid; offload just repoints every
  param/buffer at the replica and frees the GPU tensors. Only **onload** transfers
  (pinned H2D from the replica).
- **No prefetch** (by design).
- **Online** — residency is reconciled at the top of each `encode()`, which the
  engine already runs under `_encoder_lock`, so flips land strictly between
  forwards. Driven by an env flag or a re-read control file (the InfUMA seam).

### Measured on `multilingual-e5-large` (A800, Search-R1 queries, b=1)

| mode | model VRAM | mean ms/query |
|---|---|---|
| RESIDENT (GPU fp16) | 1069 MiB | 9.0 |
| OFFLOADED (CPU fp32) | **8 MiB** | 52.8 |

- **VRAM freed by full offload: 1061 MiB (99% of the model, incl. the 489 MiB embedding table)**
- Embedding parity resident vs offloaded: **cos = 0.999971**
- Offload cost: **~9 ms** one-time (dominated by `empty_cache` returning 1 GB to
  the driver so other processes — kvcached / Faiss pool — can use it; the repoint
  itself is ~µs). Onload: **~93 ms** (pinned H2D of the whole model).
- Per-query overhead when offloaded: **+43.8 ms (≈5.9×)** — CPU fp32 compute.

Viable for the **b=1 / short-seq** query-encode regime; degrades ~linearly with
batch (a warning fires above `EMBEDDER_OFFLOAD_MAX_BATCH`). It's a
**VRAM↔latency** lever: give up ~1 GB of embedder VRAM (to kvcached/Faiss) at the
cost of ~6× encode latency, toggled online.

## How it patches (no source edits)

`faiss.server.main → faiss.server.app → faiss.engine.engine → faiss.engine.encoder`.
A dependency-free post-import hook (no `wrapt`) fires when `faiss.engine.encoder`
loads and `setattr`s wrapped `Encoder.__init__` / `Encoder.encode`. Idempotent,
version-audited, and **fail-safe**: any structural/version mismatch logs a
warning and installs nothing (server keeps serving fully on GPU).

## Enable

In `scripts/launch_faiss.sh`, before `exec ... -m faiss.server.main`:

```bash
if [ "${FAISS_EMBEDDER_OFFLOAD:-false}" = "true" ]; then
    source "${REPO_ROOT}/scripts/embedder_offload_env.sh"
    embedder_offload_enable "${REPO_ROOT}"
fi
```

Then launch with (start resident; toggle offload online via the control file):

```bash
FAISS_EMBEDDER_OFFLOAD=true FAISS_EMBEDDER_OFFLOAD_ACTIVE=0 bash scripts/launch_faiss.sh
```

**Required**: the launch config must set `use_sentence_transformer=false` so the
HF `Encoder` backend is used (`STEncoder.encode` re-homes the whole model to one
device every call, which would defeat offload).

## Environment variables

| Var | Default | Meaning |
|---|---|---|
| `EMBEDDER_OFFLOAD` | (unset) | Master gate. `1`/`true` to enable the patch. |
| `EMBEDDER_OFFLOAD_ACTIVE` | `0` | `1` = offload the whole embedder to CPU now; `0` = resident. |
| `EMBEDDER_OFFLOAD_THREADS` | `16` | CPU threads pinned around the offloaded forward (avoid 28/56 oversubscription). |
| `EMBEDDER_OFFLOAD_STRATEGY` | `s1` | Only `s1` supported. |
| `EMBEDDER_OFFLOAD_MAX_BATCH` | `1` | Warn above this batch (`0` disables). |
| `EMBEDDER_OFFLOAD_CONTROL_FILE` | (unset) | Path re-read every `encode()`; its `0`/`1` overrides `_ACTIVE` for online toggling. |

## Online toggle (InfUMA seam)

Point `EMBEDDER_OFFLOAD_CONTROL_FILE` at a file containing `0` or `1`. It is
re-read at the top of every `encode()`; writing `1` offloads the whole embedder
to CPU before the next request, `0` onloads it back. An InfUMA
`ComponentType.CUSTOM` budget driver plugs in here (`control.py`).

## InfUMA SHM integration

Enable with `EMBEDDER_OFFLOAD_SHM=1`. The embedder self-creates two minimal
POSIX-SHM segments (byte-identical to InfUMA's contracts) and runs a background
poll thread that maps InfUMA's byte budget onto the binary residency:

| segment | size | layout | writers |
|---|---|---|---|
| `/dev/shm/embedder_meminfo_{dev}` | 40 B | `MEM_INFO_FIELDS` + discrete-domain bounds | GMM writes `total_size`; embedder writes `used_size` (R or O), `prealloc_size`=0, and its measured `{O,R}` bounds |
| `/dev/shm/embedder_serving_info_{dev}` | 64 B | `SERVING_INFO_FIELDS` | InfUMA writes control; embedder writes arrival/completion/pending/batch/latency/ts |

Deliberately **minimal** — the embedder is a whole-unit **binary** component
(resident **R** or offloaded **O**), so it needs **no** 312-byte `ShmControlBlock`;
convergence is observed by InfUMA via `used_size` (kvcached-style). Budget
mapping: **onload iff budget ≥ R; offload iff budget < R** (anti-flap deadband
`[R−hysteresis, R)`, hysteresis clamped ≤ (R−O)/2).

The poll thread never flips inline; it flips under the encoder-owned `_eo_lock`
(acquiring it proves no forward is in flight), re-reads the budget under the lock
(skips superseded targets), publishes footprint from the *committed* residency
(a transition in progress is reported worst-case resident), and backs off on
onload OOM. `encode()` holds `_eo_lock` for the whole forward, so residency is
stable per request. `stop()` joins the thread before teardown.

### InfUMA side + registration

`infuma.connectors.EmbedderConnector` (SHM-only, modeled on `KVCachedConnector`)
opens the existing segments and drives `set_memory_budget`. Register it from the
daemon that owns the `InfUMAManager`:

```python
from embedder.offload.gmm_register import register_embedder
# after the embedder server created its SHM:
register_embedder(manager, device_id=0, resident_bytes=R, offloaded_bytes=O)
# -> registers EmbedderConnector for ComponentType.CUSTOM and the component with
#    MemoryConfig(min_guarantee=O, max_limit=R, priority_tier=LOW)
```

Then InfUMA drives it: `manager.set_component_budget("embedder", O)` offloads
(donates ~R−O VRAM to Faiss/kvcached), `..., R)` onloads. As a `LOW`-priority
donor it is offloaded first under pressure; onload must be sequenced after the
higher-priority consumers actually free VRAM (else it OOMs → reverts to CPU).

### SHM env knobs

| Var | Default | Meaning |
|---|---|---|
| `EMBEDDER_OFFLOAD_SHM` | (unset) | Enable the SHM control plane. |
| `EMBEDDER_OFFLOAD_SHM_DEVICE` | `0` | Device id in the segment names. |
| `EMBEDDER_OFFLOAD_SHM_POLL_MS` | `30` | Poll interval. |
| `EMBEDDER_OFFLOAD_SHM_GRACE_MS` | `60` | Grace before an eager (idle) flip. |
| `EMBEDDER_OFFLOAD_SHM_LOCK_MS` | `10` | Eager-flip lock-acquire timeout. |
| `EMBEDDER_OFFLOAD_SHM_HYSTERESIS_MIB` | `64` | Anti-flap deadband below R (clamped ≤ (R−O)/2). |

## Cost / scope

- Persistent **pinned host RAM** for the replica ≈ the model size in fp16
  (~1.07 GiB for e5) — held even while GPU-resident.
- Single-GPU HF `Encoder` path only (not `STEncoder`, not accelerate-dispatched
  tp≥2); guarded by `compat.check` (fail-safe no-op otherwise).
- Requires a homogeneous `encoder.layer` ModuleList with no per-layer buffers
  (holds for e5 / BERT-family).

## Kill switch

Unset `FAISS_EMBEDDER_OFFLOAD` (or `EMBEDDER_OFFLOAD`) → the bootstrap does
nothing; behavior is byte-for-byte pristine.
