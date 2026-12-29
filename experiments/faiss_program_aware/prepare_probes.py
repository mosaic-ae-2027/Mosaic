#!/usr/bin/env python3
"""Match the native small-batch CPU coarse quantizer, retaining original input."""
import hashlib
import json
from pathlib import Path
import numpy as np
import faiss
ROOT=Path(__file__).resolve().parents[2]
source=ROOT/'microbench/v3/inputs-program-residency-all-eligible'
output=Path(__file__).parent/'inputs';output.mkdir(exist_ok=True)
with np.load(source/'activation_cache.npz',allow_pickle=False) as f:cache={k:f[k].copy() for k in f.files}
with np.load(source/'embeddings.npz',allow_pickle=False) as f:
 lookup=dict(zip(map(str,f['queries']),f['embeddings']))
embeddings=np.stack([lookup[str(q)] for q in cache['queries']])
index=faiss.read_index('/opt/mosaic-ae/data/wiki-25-corpus/e5_IVF4096,Flat.index',faiss.IO_FLAG_MMAP|faiss.IO_FLAG_READ_ONLY)
quantizer=faiss.extract_index_ivf(index).quantizer
faiss.omp_set_num_threads(1)
parts=[]
for start in range(0,len(embeddings),4):
 _,p=quantizer.search(embeddings[start:start+4],512);parts.append(p)
actual=np.concatenate(parts).astype(np.int32)
differences=[]
for q,(old,new) in enumerate(zip(cache['probe_ids'],actual)):
 lost=set(map(int,old))-set(map(int,new));added=set(map(int,new))-set(map(int,old))
 if lost or added:differences.append({'query':q,'old_only':sorted(lost),'new_only':sorted(added)})
cache['probe_ids']=actual
path=output/'activation_runtime_batch4.npz';np.savez_compressed(path,**cache)
manifest={'reason':'Native live scheduler uses batches <=4; source cache used a large BLAS batch with different boundary rounding.',
          'nprobe':512,'batch_size':4,'queries':len(embeddings),'set_differences':differences,
          'source_sha256':hashlib.sha256((source/'activation_cache.npz').read_bytes()).hexdigest(),
          'output_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
(output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
