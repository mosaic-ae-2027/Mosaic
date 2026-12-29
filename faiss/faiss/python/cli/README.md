# faissctl

Unified CLI for Faiss GPU memory pool and IVF list management.

## Pool metrics: Ctrl vs MemInfo

`faissctl` reads **two** shared-memory segments and surfaces both views:

| Segment | Path | Size | What it describes |
|---|---|---|---|
| ShmControlBlock | `/dev/shm/faiss_gpu_pool_ctrl_{dev}` | 312 B | Elastic `PreallocMemoryPool` — the budget you control via `expand` / `shrink` |
| MemInfoBlock    | `/dev/shm/faiss_gpu_pool_meminfo_{dev}` | 24 B or 32 B | Engine-level accounting — includes pinned oversized IVF lists |

### Why they differ

Oversized IVF lists (GPU-interleaved size > `kDefaultMinChunkSize`, i.e. 64 MiB) are
**pinned** outside the elastic pool via `AllocType::PinnedIVFOversized` (default
`pin_oversized_ivf_lists = True`). They stay GPU-resident, never participate in
`shrink` / `expand` / eviction, and are accounted in `MemInfoBlock.total_size`
(INV-PIN-9) but **not** in `ShmControlBlock.actualSizeBytes`.

That means:

```
MemInfo Total  =  Pool Total (Ctrl)  +  Pinned Oversized
```

`faissctl pool stats` prints both. `InfUMA` reads the MemInfo view; so for
cross-component consistency, prefer `MemInfo Total` / `MemInfo Utilization` when
comparing against InfUMA logs.

## Upper Bound (MUB)

`MemInfoBlock.upper_bound_size` (offset 24, 32 B layout only) is the
**Max-Useful-Budget** — further `pool expand` beyond this is clamped by the C++
pool loop and returns `status=PARTIAL (3)`.

- `faissctl pool expand X`: warns if `X > MUB`; on an interactive TTY it also
  asks for confirmation. `--force` / `-f` skips both.
- `faissctl pool stats`: shows `Upper Bound (MUB)` and `Room to Expand`.
- Legacy 24 B MemInfo deployments (MUB not published yet): `n/a`.

## Backward compatibility

All JSON keys from the previous release are preserved with unchanged semantics:

- `total_bytes`, `used_bytes`, `available_bytes`, `utilization` — from Ctrl.

New keys introduced for MemInfo awareness (each is `null` when the MemInfo SHM
is unavailable):

- `meminfo_total_bytes`, `meminfo_used_bytes`, `meminfo_utilization`
- `prealloc_bytes`
- `upper_bound_bytes`
- `pinned_oversized_bytes`
- `room_to_expand_bytes`
