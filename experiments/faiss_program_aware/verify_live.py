#!/usr/bin/env python3
"""Join actual request traces to the frozen layout; verify FIFO and residency."""
import argparse
import json
from pathlib import Path
import numpy as np
from offline import Experiment, write_json, write_csv


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    cfg=json.loads((a.base/'offline/frozen_config.json').read_text());exp=Experiment(cfg)
    episodes={e['episode_id']:e for e in json.loads((a.base/'offline/live_episodes.json').read_text())}
    summaries=[];decomposition=[]
    for rp in sorted((a.base/'live').glob('*/report.json')):
        report=json.loads(rp.read_text());assert report['valid']
        runtime=json.loads(rp.with_name('runtime.json').read_text())
        assert runtime['omp_environment']=='4' and runtime['omp_threads']==4 and runtime['cpu_offload_omp_threads_per_shard']==4
        rows=[json.loads(s) for s in rp.with_name('requests.jsonl').read_text().splitlines()]
        by={f"{r['episode_id']}:{r['arm']}:{r['phase']}:{r['ordinal']}":r for r in rows}
        assert len(by)==len(rows)
        seen=set();batches=set();count=0;max_drift=0
        for path in rp.parent.glob('traces/*.jsonl'):
            for line in path.open():
                t=json.loads(line);source=t['source_id'];r=by[source]
                assert source not in seen;seen.add(source)
                e=episodes[r['episode_id']]
                resident=set(e['common_resident'] if r['phase']=='warm_common' else e['layouts'][r['arm']])|exp.pinned
                probes=list(map(int,exp.probes[r['query_index']]))
                search=t['search'];sched=t['scheduler']
                assert set(search['probed_list_ids'])==set(probes)
                expected=sum(i in resident for i in probes)
                assert search['gpu_probe_count']==expected
                assert search['probe_count']==cfg['nprobe']
                assert search['pool_total_bytes']==cfg['live']['budget_gib']*2**30
                assert not search['loaded_list_ids'] and not search['evicted_list_ids']
                assert sched['scheduler_type']=='FifoScheduler'
                assert sched['batch_size']<=cfg['live']['batch_size']
                batches.add(sched['batch_size']);count+=1
                d={'workload':r['workload'],'arm':r['arm'],'replicate':r['replicate'],'pair_index':r['pair_index'],
                   'episode_id':r['episode_id'],'phase':r['phase'],'ordinal':r['ordinal'],
                   'batch_size':sched['batch_size'],'queue_ms':t['latency_us']['queue_wait_us']/1000,
                   'search_ms':t['batch_timing_us']['search_us']/1000,
                   'server_total_ms':t['latency_us']['total_us']/1000,
                   'client_total_ms':r['latency_ms'],'send_lag_ms':r['send_lag_ms'],
                   'actual_list_hit':expected/len(probes),
                   'actual_byte_hit':sum(int(exp.payload[i]) for i in probes if i in resident)/sum(int(exp.payload[i]) for i in probes)}
                decomposition.append(d)
        assert len(seen)==len(rows)
        summaries.append({'run':rp.parent.name,'requests_verified':count,'batch_sizes':sorted(batches),
                          'fixed_layout':True,'correct_probe_ids':True,'resident_probe_count_exact':True,'fifo_only':True})
    expected=18
    if not a.allow_partial:assert len(summaries)==expected,(len(summaries),expected)
    result={'valid':len(summaries)==expected,'completed_runs':len(summaries),'expected_runs':expected,
            'requests_verified':sum(r['requests_verified'] for r in summaries),'runs':summaries}
    write_json(a.base/'live_trace_validation.json',result)
    if decomposition:write_csv(a.base/'analysis/live_decomposition_requests.csv',decomposition)
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},indent=2))

if __name__=='__main__':main()
