#!/usr/bin/env python3
"""Aggregate only the independently rerun single-GPU matched experiment."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import ROOT,write_json
from verify import verify


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--bootstrap',type=int,default=10000)
    a=p.parse_args();base=a.base.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    state=json.loads((base/'suite_state.json').read_text());assert state['valid'] and len(state['completed'])==8
    protocol=json.loads((base/'live_protocol.json').read_text())
    for path,expected in protocol['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,('measurement_source_changed',path)
    target=state['target_gpu_uuid'];snapshots=0;target_process_samples=0
    for line in (base/'resource_samples.jsonl').open():
        sample=json.loads(line);snapshots+=1
        for row in sample['processes'].splitlines():
            fields=[x.strip() for x in row.split(',',2)]
            if fields[0]!=target:continue
            assert int(fields[1])==sample['expected_pid'],('foreign_process_on_target_gpu',sample['ts'],row)
            target_process_samples+=1
    assert snapshots>0 and target_process_samples>0
    write_json(out/'resource_validation.json',{'valid':True,'snapshots':snapshots,'target_process_samples':target_process_samples,
        'no_foreign_target_gpu_process_observed':True,'measurement_sources_unchanged':True,
        'scope':'30-second snapshots; shared host CPU activity is not excluded by this check.'})
    blocks=sorted((base/'live').glob('*/report.json'));assert len(blocks)==6
    all_rows=[];sources={}
    for path in blocks:
        rows,result=verify(path.parent,base/'offline');assert result['valid'];all_rows.extend(rows)
        for name in ['report.json','runtime.json','requests.jsonl','trace_validation.json']:
            pth=path.parent/name;sources[str(pth.relative_to(ROOT))]=hashlib.sha256(pth.read_bytes()).hexdigest()
    all_df=pd.DataFrame(all_rows);all_df.to_csv(out/'all_measured_phases.csv',index=False)
    df=all_df[all_df.phase=='open_loop'].copy();assert len(df)==64800
    df.to_csv(out/'matched_requests.csv',index=False)
    diversity=df.groupby(['workload','program_id','pair_index','branch'],as_index=False).agg(unique_queries=('query_index','nunique'),timed_requests_across_methods_and_repeats=('query_index','size'))
    diversity.to_csv(out/'query_diversity.csv',index=False)
    methods={'lru':'LRU','history':'LFU','program':'Ours'}
    summaries=[];repeats=[];effects=[];queue=[];decomp=[];tails=[]
    for w in ['deep_research','search_r1']:
        values={};bytes_hit={};bytes_demand={};query_ref=None
        for arm,method in methods.items():
            g=df[(df.workload==w)&(df.arm==arm)].sort_values(['pair_index','replicate','branch','ordinal'])
            assert len(g)==10800 and g.program_id.nunique()==12
            assert (g.groupby(['pair_index','replicate','branch']).size()==300).all()
            query=g.query_index.to_numpy()
            if query_ref is None:query_ref=query
            else:assert np.array_equal(query_ref,query)
            summaries.append({'workload':w,'method':method,'arm':arm,'measured':True,
                'byte_hit_percent':100*g.gpu_hit_bytes.sum()/g.probe_demand_bytes.sum(),
                'list_hit_percent':100*g.gpu_hit_lists.sum()/g.probe_lists.sum(),
                'p95_ms':np.percentile(g.latency_ms,95),'p99_ms':np.percentile(g.latency_ms,99),
                'requests':len(g),'unique_queries':int(g.query_index.nunique()),'independent_pairs':6,'programs':12,'repeats':3,'rps':g.rps.iloc[0],
                'budget_gib':20,'gpu_count':1,'missing_reason':''})
            decomp.append({'workload':w,'method':method,'queue_mean_ms':g.queue_ms.mean(),'search_mean_ms':g.search_ms.mean(),
                'latency_mean_ms':g.latency_ms.mean(),'send_lag_mean_ms':g.send_lag_ms.mean(),'send_lag_max_ms':g.send_lag_ms.max(),
                'cpu_miss_payload_mean_mib':((g.probe_demand_bytes-g.gpu_hit_bytes)/2**20).mean()})
            threshold=float(np.percentile(g.latency_ms,99));tail=g[g.latency_ms>=threshold]
            dominant=tail.program_id.value_counts()
            tails.append({'workload':w,'method':method,'p99_ms':threshold,'tail_requests':len(tail),
                'tail_queue_share':float(tail.queue_ms.sum()/tail.latency_ms.sum()),
                'tail_search_mean_ms':float(tail.search_ms.mean()),
                'tail_cpu_miss_mean_mib':float(((tail.probe_demand_bytes-tail.gpu_hit_bytes)/2**20).mean()),
                'tail_unique_queries':int(tail.query_index.nunique()),'tail_programs':int(tail.program_id.nunique()),
                'dominant_tail_program':str(dominant.index[0]),'dominant_tail_program_share':float(dominant.iloc[0]/len(tail))})
            for rep,r in g.groupby('replicate'):
                repeats.append({'workload':w,'method':method,'replicate':rep,'byte_hit_percent':100*r.gpu_hit_bytes.sum()/r.probe_demand_bytes.sum(),
                    'p99_ms':np.percentile(r.latency_ms,99),'requests':len(r)})
            for (rep,episode),r in g.groupby(['replicate','episode_id']):
                r=r.sort_values('ordinal')
                queue.append({'workload':w,'method':method,'replicate':rep,'episode_id':episode,
                    'queue_first50_ms':r.queue_ms.iloc[:50].mean(),'queue_last50_ms':r.queue_ms.iloc[-50:].mean(),
                    'queue_last_minus_first50_ms':r.queue_ms.iloc[-50:].mean()-r.queue_ms.iloc[:50].mean(),
                    'p99_ms':np.percentile(r.latency_ms,99),'byte_hit_percent':100*r.gpu_hit_bytes.sum()/r.probe_demand_bytes.sum()})
            values[arm]=g.latency_ms.to_numpy().reshape(6,3,2,300)
            bytes_hit[arm]=g.gpu_hit_bytes.to_numpy().reshape(6,3,2,300).sum(axis=-1)
            bytes_demand[arm]=g.probe_demand_bytes.to_numpy().reshape(6,3,2,300).sum(axis=-1)
        rng=np.random.default_rng(20260910);tail_boot={arm:[] for arm in methods};hit_boot={arm:[] for arm in methods}
        for start in range(0,a.bootstrap,100):
            count=min(100,a.bootstrap-start);pairs=rng.integers(0,6,size=(count,6));reps=rng.integers(0,3,size=(count,3))
            for arm in methods:
                sample=values[arm][pairs[:,:,None],reps[:,None,:],:,:].reshape(count,-1)
                tail_boot[arm].append(np.percentile(sample,99,axis=1))
                numerator=bytes_hit[arm][pairs[:,:,None],reps[:,None,:],:].sum(axis=(1,2,3))
                denominator=bytes_demand[arm][pairs[:,:,None],reps[:,None,:],:].sum(axis=(1,2,3))
                hit_boot[arm].append(100*numerator/denominator)
        tail_boot={arm:np.concatenate(v) for arm,v in tail_boot.items()};hit_boot={arm:np.concatenate(v) for arm,v in hit_boot.items()}
        for arm in methods:
            if arm=='history':continue
            norm=tail_boot[arm]/tail_boot['history'];hitnorm=hit_boot[arm]/hit_boot['history']
            point=np.percentile(values[arm],99)/np.percentile(values['history'],99)
            point_hit=(bytes_hit[arm].sum()/bytes_demand[arm].sum())/(bytes_hit['history'].sum()/bytes_demand['history'].sum())
            effects.append({'workload':w,'method':methods[arm],'comparator':'LFU','normalized_p99':point,
                'normalized_p99_ci_low':np.percentile(norm,2.5),'normalized_p99_ci_high':np.percentile(norm,97.5),
                'p99_reduction_percent':100*(1-point),'p99_reduction_ci_low_percent':np.percentile(100*(1-norm),2.5),
                'p99_reduction_ci_high_percent':np.percentile(100*(1-norm),97.5),'normalized_byte_hit':point_hit,
                'normalized_byte_hit_ci_low':np.percentile(hitnorm,2.5),'normalized_byte_hit_ci_high':np.percentile(hitnorm,97.5),
                'hit_delta_pp':100*(bytes_hit[arm].sum()/bytes_demand[arm].sum()-bytes_hit['history'].sum()/bytes_demand['history'].sum()),
                'hit_delta_ci_low_pp':np.percentile(hit_boot[arm]-hit_boot['history'],2.5),
                'hit_delta_ci_high_pp':np.percentile(hit_boot[arm]-hit_boot['history'],97.5),
                'independent_pairs':6,'run_blocks':3,'bootstrap_draws':a.bootstrap})
        print('BOOTSTRAP_COMPLETE',w,flush=True)
    pd.DataFrame(summaries).to_csv(out/'matched_summary.csv',index=False)
    pd.DataFrame(repeats).to_csv(out/'matched_repeats.csv',index=False)
    pd.DataFrame(effects).to_csv(out/'paired_effects.csv',index=False)
    pd.DataFrame(queue).to_csv(out/'queue_diagnostics.csv',index=False)
    pd.DataFrame(decomp).to_csv(out/'latency_decomposition.csv',index=False)
    pd.DataFrame(tails).to_csv(out/'tail_diagnostics.csv',index=False)
    costs=[]
    for path in blocks:
        r=json.loads(path.read_text())
        for e in r['episodes']:
            costs.append({'workload':r['workload'],'method':methods[e['arm']],'replicate':r['replicate'],'episode_id':e['episode_id'],
                'migration_ms':e['move']['total_ms'],'added_gpu_bytes':e['move']['added_gpu_bytes'],
                'continuation_ms':e['continuation']['wall_s']*1000,'migration_plus_continuation_ms':e['continuation_including_move_s']*1000,
                'setup_layout_load_ms':e['layout_load_ms']})
    pd.DataFrame(costs).to_csv(out/'continuation_costs.csv',index=False)
    write_json(out/'source_manifest.json',{'valid':True,'new_gpu_experiment':True,'source_base':str(base.relative_to(ROOT)),
        'gpu_count':1,'physical_gpu_uuid':json.loads((base/'offline/frozen_config.json').read_text())['runtime_gpu_uuid'],
        'request_rows_open_loop':len(df),'formal_process_blocks':6,'arms':methods,'same_query_order_across_methods':True,
        'actual_probe_and_hit_validated':True,'no_old_four_gpu_latency_pooled':True,'source_sha256':sources,
        'bootstrap':'10000 paired draws over 6 P/Q pairs and 3 common run blocks; both branches stay together; pooled P99 on each draw.',
        'normalization':'Per workload, aggregate LFU = 1 for GPU byte hit and P99; raw values retained in CSV.',
        'cost_scope':'P99 excludes migration/selection; measured migration-plus-continuation exported separately.'})
    print(out,flush=True)

if __name__=='__main__':main()
