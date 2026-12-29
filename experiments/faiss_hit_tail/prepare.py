#!/usr/bin/env python3
"""Prepare an independent single-GPU matched LRU/LFU/Program experiment."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/faiss_program_aware'))
from offline import Experiment as OriginalExperiment, GIB, digest, write_json, write_csv

class Experiment(OriginalExperiment):
    def __init__(self,config):
        super().__init__(config)
        assert config['gpu_count']==1
        self.owner=np.zeros_like(self.owner)
        self.eligible=[np.array([i for i in range(len(self.payload)) if i not in self.pinned],dtype=int)]

    def select(self,history,program,budget,previous=None):
        target=int(budget*GIB*self.config['payload_fill_fraction'])
        move_cap=int(self.config['migration_cap_gib']*GIB)
        ids=self.eligible[0];chosen=set();used=moved=0
        def add(ranked,cap):
            nonlocal used,moved
            for raw in ranked:
                i=int(raw)
                if i in chosen:continue
                size=int(self.gpu_bytes[i]);new=size if previous is not None and i not in previous else 0
                if used+size<=cap and (previous is None or moved+new<=move_cap):
                    chosen.add(i);used+=size;moved+=new
        ranked=sorted(ids,key=lambda i:(-history[i],-(previous is not None and int(i) in previous),int(i)))
        if program is None:add(ranked,target)
        else:
            add(ranked,int(target*self.config['lfu_core_fraction']))
            hs=np.log1p(history[ids])/np.log1p(max(float(history[ids].max()),1))
            pmax=float(program[ids].max());ps=np.log1p(program[ids])/np.log1p(pmax) if pmax else np.zeros(len(ids))
            score=dict(zip(ids,self.config['history_weight']*hs+self.config['program_weight']*ps))
            add(sorted(ids,key=lambda i:(-score[i],-history[i],-(previous is not None and int(i) in previous),int(i))),target)
        return sorted(chosen),{'gpu_bytes_by_shard':[used],'added_gpu_bytes_by_shard':[moved],
            'fill_attainment':used/target,'target_per_shard':target}


def build_episodes(exp,split):
    episodes=[];metrics=[];cfg=exp.config
    for w in ['deep_research','search_r1']:
        count=cfg['live']['calibration_pairs_per_workload'] if split=='calibration' else cfg['live']['test_pairs_per_workload']
        for pair_index,(left,right) in enumerate(exp.pairs(w,split)[:count]):
            hist=exp.history(w,left,right,cfg['live']['interference_requests'])
            hs=exp.history_score(hist,'lfu0');ls=exp.history_score(hist,'lru');budget=cfg['live']['budget_gib']
            common,_=exp.select(hs,None,budget);lru,lru_meta=exp.select(ls,None,budget,common)
            for branch,pid in enumerate([left,right]):
                program=exp.programs[w][pid];fp=exp.footprint(program['prefix'])
                ours,ours_meta=exp.select(hs,fp,budget,common)
                e={'episode_id':f'{split}-{w}-p{pair_index:03d}-b{branch}-g20-k64','workload':w,'program_id':pid,
                    'pair_index':pair_index,'branch':branch,'budget_gib':budget,'common_resident':common,
                    'prefix_queries':program['prefix'],'future_queries':program['suffix'],
                    'first_return_queries':program['first_return'],'warm_common_queries':hist[-4:],
                    'common_state_digest':digest({'history':hist,'lfu':hs.tolist(),'lru':ls.tolist(),'common':common}),
                    'layouts':{'lru':lru,'history':common,'program':ours}}
                for arm,layout in e['layouts'].items():
                    used=int(exp.gpu_bytes[layout].sum());added=int(exp.gpu_bytes[list(set(layout)-set(common))].sum())
                    fill=used/(budget*GIB*cfg['payload_fill_fraction'])
                    assert .98<=fill<=1 and added<=cfg['migration_cap_gib']*GIB
                    assert not(set(layout)&exp.pinned)
                    metrics.append({'split':split,'workload':w,'pair_index':pair_index,'branch':branch,'program_id':pid,
                        'arm':arm,'episode_id':e['episode_id'],'resident_gpu_bytes':used,'added_gpu_bytes':added,
                        'fill_attainment':fill,**exp.metrics(e['future_queries'],layout)})
                episodes.append(e)
    return episodes,metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((ROOT/'experiments/faiss_program_aware/experiment.json').read_text())
    cfg.update(schema='faiss-hit-tail-single-gpu-v1',gpu_count=1,arms=['lru','history','program'])
    cfg['live'].update(arms=['lru','history','program'],calibration_pairs_per_workload=1)
    cfg['scope']='Independent 1 x A800 rerun; same full CPU index and real continuation queries, one-shot residency decisions with 20 GiB elastic pool and equal 2 GiB migration cap. All arms share FIFO, CPU offload, OMP=4. No cross-hardware latency pooling.'
    cfg['coarse_quantizer']='CPU common quantizer in an IndexShardsIVF wrapper with one GPU shard; same small-batch probes as the accepted experiment'
    cfg['runtime_gpu_uuid']=__import__('os').environ.get('FAISS_HIT_TAIL_GPU_UUID','GPU-00000000-0000-0000-0000-000000000000')
    cfg['run_order']='Three run-level repeat blocks; rotate lru/history/program within each episode, reverse episode order in odd blocks; same CPU warm-up for each arm.'
    cfg['live']['run_timeout_s']=14400
    cfg['live']['unloaded_requests_per_episode']=16
    cfg['live']['open_loop_requests_per_episode']=300
    exp=Experiment(cfg);tests,tm=build_episodes(exp,'test');calibration,cm=build_episodes(exp,'calibration')
    write_json(out/'frozen_config.json',cfg);write_json(out/'live_episodes.json',tests);write_json(out/'calibration_episodes.json',calibration)
    write_json(out/'splits.json',exp.splits);write_json(out/'chosen_history.json',{'deep_research':'lfu0','search_r1':'lfu0'})
    write_csv(out/'episode_metrics.csv',tm+cm)
    write_json(out/'manifest.json',{'valid':True,'test_episodes':len(tests),'calibration_episodes':len(calibration),
        'arms':cfg['live']['arms'],'gpu_count':1,'physical_gpu_uuid':cfg['runtime_gpu_uuid'],
        'pinned_ids':sorted(exp.pinned),'pinned_gpu_bytes':int(exp.gpu_bytes[list(exp.pinned)].sum()),
        'capacity_and_migration_checked':True,'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),exp.activation_path,exp.source/'workloads.json',exp.source/'embeddings.npz']},
        'lru_ties':'Last observed query ordinal, then retained current resident, then ascending list ID. All probes of one query share one ordinal.',
        'lru_scope':'One-shot LRU ranked layout subject to the same 2 GiB incremental migration cap; not continuously updating online LRU.',
        'tail_protocol':'300-request finite open-loop window per episode/arm/repeat; planned-arrival timestamps; load fraction .6 of independent calibration minimum across all three arms and both branches.'})
    print(out,flush=True)

if __name__=='__main__':main()
