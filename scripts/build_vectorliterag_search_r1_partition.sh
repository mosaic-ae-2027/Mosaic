#!/usr/bin/env bash
# Build VectorLiteRAG-AE's SLO-aware hot/cold IVF partition for the canonical
# 500-task Search-R1 replay.  All output stays in this repository; the external
# VectorLiteRAG-AE worktree is imported read-only.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VECTORLITERAG_REPO="${VECTORLITERAG_REPO:-${REPO_DIR}/../VectorLiteRAG-AE}"
VECTORLITERAG_PYTHON="${VECTORLITERAG_PYTHON:-${VECTORLITERAG_REPO}/.venv/bin/python}"
# The path documented by VectorLiteRAG-AE moved.  This compatible py3.10 GPU
# FAISS build supplies the stock APIs used by its partitioner and runtime.
VECTORLITERAG_FAISS_PY="${VECTORLITERAG_FAISS_PY:-${REPO_DIR}/faiss/build/faiss/python}"

INDEX_PATH="${INDEX_PATH:-/opt/mosaic-ae/data/wiki-25-corpus/e5_IVF4096,Flat.index}"
EMBEDDER_MODEL_PATH="${EMBEDDER_MODEL_PATH:-/opt/mosaic-ae/models/multilingual-e5-large}"
SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS:-${REPO_DIR}/data/search-r1/records-1.jsonl}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
NGPU="${NGPU:-4}"
NPROBE="${NPROBE:-512}"
SEARCH_SLO_MS="${SEARCH_SLO_MS:-400}"
# Per-GPU GiB budget: 3 GiB/GPU * 4 GPUs = 12 GiB total GPU hot IVF capacity.
GPU_INDEX_BUDGET_GB="${GPU_INDEX_BUDGET_GB:-3}"
EXPECTED_BATCH_SIZE="${EXPECTED_BATCH_SIZE:-8}"
SAMPLE_QUERIES="${SAMPLE_QUERIES:-4000}"

PARTITION_ID="${PARTITION_ID:-vectorliterag-search-r1-4a800-slo400-budget3g-total12g-$(date -u +%Y%m%d-%H%M%S)}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/results/retrieval_calibration/${PARTITION_ID}}"
mkdir -p "${OUT_DIR}"

for required in "${VECTORLITERAG_REPO}/tools/sr1/vlite_partition.py" \
  "${VECTORLITERAG_PYTHON}" "${VECTORLITERAG_FAISS_PY}" "${INDEX_PATH}" \
  "${EMBEDDER_MODEL_PATH}" "${SEARCH_R1_RECORDS}"; do
  [[ -e "${required}" ]] || { echo "required path not found: ${required}" >&2; exit 2; }
done

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${VECTORLITERAG_FAISS_PY}:${VECTORLITERAG_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

"${VECTORLITERAG_PYTHON}" -c \
  'import faiss, sentence_transformers; assert faiss.get_num_gpus() >= 4; print(f"faiss={faiss.__file__} gpus={faiss.get_num_gpus()} sentence_transformers={sentence_transformers.__version__}")'

"${VECTORLITERAG_PYTHON}" "${VECTORLITERAG_REPO}/tools/sr1/vlite_partition.py" \
  --task sr1 \
  --index "${INDEX_PATH}" \
  --trace "${SEARCH_R1_RECORDS}" \
  --e5 "${EMBEDDER_MODEL_PATH}" \
  --ngpu "${NGPU}" \
  --nprobe "${NPROBE}" \
  --sample_q "${SAMPLE_QUERIES}" \
  --search_slo_ms "${SEARCH_SLO_MS}" \
  --exp_batch_size "${EXPECTED_BATCH_SIZE}" \
  --gpu_index_budget_gb "${GPU_INDEX_BUDGET_GB}" \
  --out "${OUT_DIR}" \
  2>&1 | tee "${OUT_DIR}/build.log"

"${VECTORLITERAG_PYTHON}" - "${OUT_DIR}" "${SEARCH_R1_RECORDS}" \
  "${VECTORLITERAG_REPO}" "${INDEX_PATH}" "${EMBEDDER_MODEL_PATH}" \
  "${NPROBE}" "${NGPU}" "${SEARCH_SLO_MS}" "${GPU_INDEX_BUDGET_GB}" <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
trace = Path(sys.argv[2])
vector_repo = Path(sys.argv[3])
index = Path(sys.argv[4])
e5 = Path(sys.argv[5])
nprobe, ngpu = int(sys.argv[6]), int(sys.argv[7])
slo, budget = float(sys.argv[8]), float(sys.argv[9])
meta = json.loads((out / "partition_meta.json").read_text())
assert meta["task"] == "sr1"
assert int(meta["nprobe"]) == nprobe
assert int(meta["ngpu"]) == ngpu
assert int(meta["nlist"]) == 4096
for shard in range(ngpu):
    path = out / f"shard_{shard}.index"
    assert path.is_file() and path.stat().st_size > 0, path

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

commit = subprocess.check_output(
    ["git", "-C", str(vector_repo), "rev-parse", "HEAD"], text=True
).strip()
dirty = bool(subprocess.check_output(
    ["git", "-C", str(vector_repo), "status", "--porcelain"], text=True
).strip())
manifest = {
    "method": "VectorLiteRAG",
    "phase": "offline_slo_partition",
    "vectorliterag_repo": str(vector_repo),
    "vectorliterag_commit": commit,
    "vectorliterag_worktree_dirty": dirty,
    "trace": str(trace),
    "trace_sha256": sha256(trace),
    "index": str(index),
    "index_size_bytes": index.stat().st_size,
    "embedder": str(e5),
    "nprobe": nprobe,
    "ngpu": ngpu,
    "search_slo_ms": slo,
    "gpu_index_budget_gb": budget,
    "partition_meta": meta,
}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
PY

echo "VectorLiteRAG partition complete: ${OUT_DIR}"
