import json
from pathlib import Path
import numpy as np
import faiss
from offline import Experiment
base=Path('results/faiss_program_aware/20260905');cfg=json.loads((base/'offline/frozen_config.json').read_text());exp=Experiment(cfg)
index=faiss.read_index('/opt/mosaic-ae/data/wiki-25-corpus/e5_IVF4096,Flat.index',faiss.IO_FLAG_MMAP|faiss.IO_FLAG_READ_ONLY)
ivf=faiss.extract_index_ivf(index);quantizer=ivf.quantizer
centroids=quantizer.reconstruct_n(0,4096);np.save(base/'centroids.npy',centroids)
faiss.omp_set_num_threads(1)
out={'metric_type':ivf.metric_type,'query':86,'centroids':{}}
q=exp.embeddings[86:87]
for i in [3170,2439]:
 c=centroids[i].astype(np.float64);x=q[0].astype(np.float64)
 out['centroids'][i]={'dot_float64':float(np.dot(x,c)),'l2_float64':float(np.sum((x-c)**2))}
for n in [1,4,8,36]:
 batch=np.repeat(q,n,axis=0);d,p=quantizer.search(batch,512)
 out['cpu_batch_'+str(n)]={'frozen_only':sorted(set(map(int,exp.probes[86]))-set(map(int,p[0]))),'runtime_only':sorted(set(map(int,p[0]))-set(map(int,exp.probes[86]))),'last_distance':float(d[0,-1])}
(base/'quantizer_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
