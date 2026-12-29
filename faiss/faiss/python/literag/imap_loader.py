"""# VectorLiteRAG: upstream-compatible .imap mapping table loader.

Mirrors `VectorLiteRAG-AE/index/index_wrapper.py:531-549` `_load_mapping_table`.
The .imap file is a binary stream of `(orig_cid, shard_id, new_cid)` int32
triplets. `shard_id == -1` indicates the cluster is NOT on any GPU shard
(CPU fallback only). `new_cid` is the cluster's local ID within its owning
shard's IVF index (or arbitrary when shard_id == -1).

Key difference vs the deprecated partition_artifacts.py JSON/npz schema:
- Binary format (faster, fits upstream tooling)
- CPU fallback supported via shard_id == -1 (upstream-faithful semantics)
- list_id_in_shard tracked separately (mirrors upstream cid_lut)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np


def load_imap_triplets(path: str | Path) -> Dict[str, Any]:
    """Load upstream-format .imap triplets.

    Returns:
        {
            "nlist": int,                 # max(orig_cid) + 1
            "num_shards": int,            # max(shard_id) + 1 (excluding -1)
            "list_to_shard": List[int],   # shard_id per orig_cid; -1 = CPU
            "list_id_in_shard": List[int],# new_cid per orig_cid; -1 if CPU
        }

    Raises ValueError on malformed input. Validates:
      - file size divisible by 3 * sizeof(int32)
      - orig_cid in [0, nlist), shard_id in {-1} ∪ [0, num_shards)
      - each orig_cid appears at most once
      - all orig_cid in [0, nlist) are covered
    """
    input_path = Path(path).expanduser()
    if not input_path.exists():
        raise FileNotFoundError(f".imap mapping table not found: {input_path}")

    raw = np.fromfile(str(input_path), dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"{input_path}: empty .imap file")
    if raw.size % 3 != 0:
        raise ValueError(
            f"{input_path}: not a valid .imap (size {raw.size} not divisible by 3)"
        )
    triplets = raw.reshape(-1, 3)

    orig = triplets[:, 0]
    shard = triplets[:, 1]

    if int(orig.min()) < 0:
        raise ValueError(
            f"{input_path}: orig_cid must be >= 0, got min={int(orig.min())}"
        )

    nlist = int(orig.max()) + 1
    if triplets.shape[0] != nlist:
        # Upstream allows missing orig_cids (treated as CPU). For our refactor we
        # require every cid in [0, nlist) to appear exactly once (cleaner contract).
        present = set(int(x) for x in orig.tolist())
        missing = [c for c in range(nlist) if c not in present]
        if missing:
            raise ValueError(
                f"{input_path}: .imap missing entries for cluster ids {missing[:16]}"
            )
        if len(present) != triplets.shape[0]:
            raise ValueError(
                f"{input_path}: duplicate orig_cid in .imap"
            )

    valid_shard = shard[shard >= 0]
    num_shards = int(valid_shard.max()) + 1 if valid_shard.size else 0

    # Validate shard ids
    if int(shard.min()) < -1:
        raise ValueError(
            f"{input_path}: shard_id must be >= -1, got min={int(shard.min())}"
        )

    list_to_shard = [-1] * nlist
    list_id_in_shard = [-1] * nlist
    for o, s, n in triplets.tolist():
        list_to_shard[int(o)] = int(s)
        list_id_in_shard[int(o)] = int(n) if int(s) >= 0 else -1

    return {
        "nlist": nlist,
        "num_shards": num_shards,
        "list_to_shard": list_to_shard,
        "list_id_in_shard": list_id_in_shard,
    }


def save_imap_triplets(
    path: str | Path,
    *,
    list_to_shard: Iterable[int],
    list_id_in_shard: Iterable[int],
    atomic: bool = True,
) -> Dict[str, int]:
    """Persist .imap triplets atomically.

    Args:
        path: target .imap file path
        list_to_shard: per-cluster shard id; -1 for CPU fallback
        list_id_in_shard: per-cluster local id within its shard; -1 for CPU
        atomic: when True, write to .tmp then os.replace (default True)

    Returns:
        {"nlist": ..., "num_shards": ..., "cpu_clusters": #(-1 entries)}
    """
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    shard_arr = np.asarray(list(list_to_shard), dtype=np.int32)
    new_arr = np.asarray(list(list_id_in_shard), dtype=np.int32)
    if shard_arr.shape != new_arr.shape:
        raise ValueError(
            f"list_to_shard length {shard_arr.shape[0]} != "
            f"list_id_in_shard length {new_arr.shape[0]}"
        )
    nlist = int(shard_arr.shape[0])
    if nlist <= 0:
        raise ValueError("cannot save empty .imap")

    orig_arr = np.arange(nlist, dtype=np.int32)
    triplets = np.stack([orig_arr, shard_arr, new_arr], axis=1)

    valid_shard = shard_arr[shard_arr >= 0]
    num_shards = int(valid_shard.max()) + 1 if valid_shard.size else 0
    cpu_clusters = int((shard_arr < 0).sum())

    if atomic:
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        triplets.tofile(str(tmp_path))
        import os
        os.replace(str(tmp_path), str(output_path))
    else:
        triplets.tofile(str(output_path))

    return {
        "nlist": nlist,
        "num_shards": num_shards,
        "cpu_clusters": cpu_clusters,
    }


def derive_list_ids_per_shard(
    list_to_shard: Iterable[int],
    num_shards: int,
) -> List[List[int]]:
    """Derive {shard_id: [list_ids]} mapping from a list_to_shard table.

    Lists with shard_id == -1 are excluded (they're CPU-only).
    """
    if num_shards <= 0:
        return []
    per_shard: List[List[int]] = [[] for _ in range(num_shards)]
    for lid, sid in enumerate(list_to_shard):
        sid_int = int(sid)
        if 0 <= sid_int < num_shards:
            per_shard[sid_int].append(int(lid))
    return per_shard
