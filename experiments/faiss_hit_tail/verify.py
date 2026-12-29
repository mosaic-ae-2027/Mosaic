#!/usr/bin/env python3
"""Verify single-GPU frozen layouts against every actual request trace."""
import argparse,json
from pathlib import Path
import numpy as np
from prepare import Experiment,write_json


def verify(folder,offline):
    config=json.loads((offline/'frozen_config.json').read_text());exp=Experiment(config)
    eps={e['episode_id']:e for file in ['live_episodes.json','calibration_episodes.json'] for e in json.loads((offline/file).read_text())}
    report=json.loads((folder/'report.json').read_text());assert report['valid']
    runtime=json.loads((folder/'runtime.json').read_text())
    assert runtime['gpu_count']==1 and runtime['omp_environment']=='4' and runtime['omp_threads']==4
    assert runtime['scheduling_strategy']=='naive' and runtime['batch_size']==4 and runtime['nprobe']==512
    rows=[json.loads(l) for l in (folder/'requests.jsonl').open()]
    requests={f"{r['episode_id']}:{r['arm']}:{r['phase']}:{r['ordinal']}":r for r in rows};assert len(requests)==len(rows)==report['request_count']
    seen=set();batch_sizes=set();decomp=[]
    for path in sorted((folder/'traces').glob('*.jsonl')):
        for line in path.open():
            t=json.loads(line);source=t['source_id'];assert source not in seen;seen.add(source);r=requests[source]
            e=eps[r['episode_id']];layout=e['common_resident'] if r['phase']=='warm_common' else e['layouts'][r['arm']]
            resident=set(layout)|exp.pinned;probes=exp.probes[r['query_index']];search=t['search'];sched=t['scheduler']
            assert set(search['probed_list_ids'])==set(map(int,probes)),source
            hit=[int(i) in resident for i in probes];expected=sum(hit)
            assert search['gpu_probe_count']==expected,(source,search['gpu_probe_count'],expected)
            assert search['probe_count']==512 and search['pool_total_bytes']==20*2**30
            assert not search['loaded_list_ids'] and not search['evicted_list_ids']
            assert sched['scheduler_type']=='FifoScheduler' and sched['batch_size']<=4
            batch_sizes.add(sched['batch_size'])
            assert abs(r['latency_ms']-(r['complete_ns']-r['planned_ns'])/1e6)<1e-8
            decomp.append({**{k:r[k] for k in ['workload','arm','replicate','pair_index','branch','episode_id','phase','query_index','ordinal','latency_ms','send_lag_ms']},
                'program_id':e['program_id'],'gpu_hit_bytes':int(exp.payload[probes[np.array(hit)]].sum()),
                'probe_demand_bytes':int(exp.payload[probes].sum()),'gpu_hit_lists':expected,'probe_lists':512,
                'batch_size':sched['batch_size'],'queue_ms':t['latency_us']['queue_wait_us']/1000,
                'search_ms':t['batch_timing_us']['search_us']/1000,'rps':runtime['rps']})
    assert seen==set(requests)
    if not report['smoke'] and not report['calibration']:
        for arm in config['live']['arms']:
            selected=[r for r in rows if r['arm']==arm and r['phase']=='open_loop']
            assert len(selected)==12*300
    result={'valid':True,'requests':len(rows),'arms':sorted({r['arm'] for r in rows}),'fifo_only':True,
        'byte_hit_from_verified_actual_probes':True,'fixed_layout':True,'gpu_count':1,'omp_environment':4,'batch_sizes':sorted(batch_sizes)}
    write_json(folder/'trace_validation.json',result)
    return decomp,result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--offline',type=Path,required=True);a=p.parse_args()
    _,r=verify(a.run.resolve(),a.offline.resolve());print(json.dumps(r),flush=True)
if __name__=='__main__':main()
