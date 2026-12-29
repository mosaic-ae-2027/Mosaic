#!/usr/bin/env python3
"""Paired hierarchical bootstrap of pooled tail latency and cost accounting."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from offline import write_csv, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args()
    reports=sorted((a.base/'live').glob('*/report.json'));assert len(reports)==18
    requests=[]
    for path in reports:
        r=json.loads(path.read_text());assert r['valid']
        requests.extend(json.loads(s) for s in path.with_name('requests.jsonl').read_text().splitlines())
    output=[]
    for workload in ['deep_research','search_r1']:
        for phase,count in [('unloaded',16),('open_loop',300)]:
            values={arm:np.full((6,3,2,count),np.nan) for arm in ['history','session','program']}
            for r in requests:
                if r['workload']==workload and r['phase']==phase:
                    values[r['arm']][r['pair_index'],r['replicate'],r['branch'],r['ordinal']]=r['latency_ms']
            assert all(np.isfinite(v).all() for v in values.values())
            rng=np.random.default_rng(20260905);bootstrap={arm:[] for arm in values}
            for start in range(0,10000,100):
                pairs=rng.integers(0,6,size=(100,6))
                # Replicate is a run-level block shared by all sampled pairs and arms.
                replicas=rng.integers(0,3,size=(100,3))
                for arm,v in values.items():
                    sampled=v[pairs[:,:,None],replicas[:,None,:],:,:].reshape(100,-1)
                    bootstrap[arm].append(np.percentile(sampled,[50,95,99],axis=1).T)
            bootstrap={arm:np.concatenate(v) for arm,v in bootstrap.items()}
            points={arm:np.percentile(v,[50,95,99]) for arm,v in values.items()}
            for comparator in ['history','session']:
                for qi,q in enumerate([50,95,99]):
                    diff=bootstrap['program'][:,qi]-bootstrap[comparator][:,qi]
                    reduction=100*(1-bootstrap['program'][:,qi]/bootstrap[comparator][:,qi])
                    output.append({'workload':workload,'phase':phase,'quantile':q,'comparator':comparator,
                                   'program_ms':float(points['program'][qi]),'comparator_ms':float(points[comparator][qi]),
                                   'delta_ms':float(points['program'][qi]-points[comparator][qi]),
                                   'delta_ci_low_ms':float(np.percentile(diff,2.5)),'delta_ci_high_ms':float(np.percentile(diff,97.5)),
                                   'reduction_percent':float(100*(1-points['program'][qi]/points[comparator][qi])),
                                   'reduction_ci_low_percent':float(np.percentile(reduction,2.5)),
                                   'reduction_ci_high_percent':float(np.percentile(reduction,97.5)),
                                   'independent_pairs':6,'process_replicates':3,'bootstrap_repetitions':10000})
            print('BOOTSTRAPPED',workload,phase,flush=True)
    write_csv(a.base/'analysis/live_pooled_tail_bootstrap.csv',output)
    write_json(a.base/'analysis/tail_bootstrap_method.json',{'unit':'6 P/Q pairs and 3 run-level replicate blocks; identical resampling indices across arms; two branches stay together',
        'statistic':'percentiles of pooled request latencies in resampled blocks; not mean of per-pair P99',
        'limitations':'six pair clusters give limited population-level precision; repeated requests only characterize conditional runtime variance',
        'draws':10000,'seed':20260905})

if __name__=='__main__':
    main()
    import subprocess, sys, os
    subprocess.run([sys.executable, str(Path(__file__).with_name('verify_provenance.py')), *sys.argv[1:]], check=True)
    subprocess.run(['/usr/bin/python3', str(Path(__file__).with_name('selection_cost.py')), *sys.argv[1:]], check=True, env={**os.environ,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    subprocess.run([sys.executable, str(Path(__file__).with_name('cost_statistics.py')), *sys.argv[1:]], check=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name('extra_plots.py')), *sys.argv[1:]], check=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name('oracle_analysis.py')), *sys.argv[1:]], check=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name('queue_analysis.py')), *sys.argv[1:]], check=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name('report.py')), *sys.argv[1:]], check=True)
