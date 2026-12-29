#!/usr/bin/env python3
"""Export an explicitly provisional first-repeat preview while later runs continue."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
spare=sorted(os.sched_getaffinity(0))[:-8][:2]
if spare:os.sched_setaffinity(0,spare)
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from prepare import ROOT,write_json
from verify import verify

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--wait',action='store_true');a=p.parse_args();base=a.base.resolve();out=a.output.resolve()
    state=json.loads((base/'suite_state.json').read_text())
    names=[f'{w}_all_r0' for w in ['deep_research','search_r1']]
    while a.wait and not set(names)<=set(state['completed']):
        if state.get('error'):raise RuntimeError(state['error'])
        time.sleep(20);state=json.loads((base/'suite_state.json').read_text())
    assert set(names)<=set(state['completed']),'Both first-repeat blocks must pass before preview'
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for name in names:
        records,validation=verify(base/'live'/name,base/'offline');assert validation['valid'];rows.extend(records)
    df=pd.DataFrame(rows);df=df[df.phase=='open_loop'].copy();assert len(df)==21600
    summary=[];repeats=[];methods={'lru':'LRU','history':'LFU','program':'Ours'}
    for w in ['deep_research','search_r1']:
        query_ref=None
        for arm,method in methods.items():
            g=df[(df.workload==w)&(df.arm==arm)].sort_values(['pair_index','branch','ordinal']);assert len(g)==3600
            if query_ref is None:query_ref=g.query_index.to_numpy()
            else:assert np.array_equal(query_ref,g.query_index.to_numpy())
            r={'workload':w,'method':method,'arm':arm,'measured':True,'provisional':True,
               'byte_hit_percent':100*g.gpu_hit_bytes.sum()/g.probe_demand_bytes.sum(),
               'p99_ms':float(np.percentile(g.latency_ms,99)),'requests':len(g),'unique_queries':int(g.query_index.nunique()),'repeats':1,
               'programs':12,'independent_pairs':6,'rps':g.rps.iloc[0],'gpu_count':1,'budget_gib':20}
            summary.append(r);repeats.append({**r,'replicate':0})
    df.to_csv(out/'matched_requests.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'matched_summary.csv',index=False)
    pd.DataFrame(repeats).to_csv(out/'matched_repeats.csv',index=False)
    write_json(out/'source_manifest.json',{'valid':True,'provisional':True,'repeat_blocks_per_workload':1,'final_planned_repeat_blocks':3,
        'sources':[str((base/'live'/name).relative_to(ROOT)) for name in names],
        'actual_requests_verified':21600,'same_hardware_same_round_all_three_methods':True,
        'no_old_four_gpu_data_used':True})
    (out/'README.md').write_text('# 首轮实测预览（临时，尚非最终结果）\n\n'
        '两项 workload 的第一轮 LRU、LFU、Ours 已通过逐请求核验，本目录只包含这两个运行块。每个 workload/策略 3,600 条 open-loop 请求，共 21,600 条。另两轮仍在运行。\n\n'
        '横、纵轴均除以同一 workload 的 LFU 合并值。当前只有一轮，图中实心点与空心点重合；尚不能判断跨轮稳定性，本目录未提供最终三轮配对置信区间。不要把此预览称为三轮最终结果。\n\n'
        '新实验使用一张 A800、20 GiB elastic pool、相同 2 GiB 新增迁入上限和固定布局；这里的 LRU 是受约束的最近使用排名布局，不是连续在线 LRU。P99 不包含迁移成本。\n\n'
        '最终三轮图、CSV 和完整解释文档将生成至 ../relative/。\n')
    env=dict(os.environ,MPLCONFIGDIR='/tmp/faiss-relative-preview-mpl')
    subprocess.run([sys.executable,str(ROOT/'scripts/plot_faiss_hit_tail_relative.py'),'--data',str(out),'--output',str(out)],env=env,check=True)
    print(out,flush=True)
if __name__=='__main__':main()
