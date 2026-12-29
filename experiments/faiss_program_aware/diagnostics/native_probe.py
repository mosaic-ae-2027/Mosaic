import json,os
import numpy as np
import faiss
# Exactly the native ThreadedIndex worker and IndexIVF list-parallel search path.
# Engine configuration calls omp_set_num_threads only in the main thread.
faiss.omp_set_num_threads(4)
rng=np.random.default_rng(20260905);d=64;data=rng.standard_normal((4096,d)).astype('float32')
shards=faiss.IndexShards(d,True,True);keep=[]
for _ in range(4):
 q=faiss.IndexFlatIP(d);index=faiss.IndexIVFFlat(q,d,16,faiss.METRIC_INNER_PRODUCT)
 index.train(data);index.add(data);index.nprobe=8;index.parallel_mode=2
 keep.append((q,index));shards.add_shard(index)
shards.search(data[:4],5)
print(json.dumps({'pid':os.getpid(),'OMP_NUM_THREADS':os.environ['OMP_NUM_THREADS'],'main_max':faiss.omp_get_max_threads()}))
