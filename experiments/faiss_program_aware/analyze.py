#!/usr/bin/env python3
"""Reproducible paired statistics and exportable figures for the fork benchmark."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from offline import write_json, write_csv

ARMS=['history','session','program','wrong_program']
NAMES={'history':'History LFU','session':'Session, liveness masked','program':'Program-aware','wrong_program':'Wrong liveness'}
COLORS={'history':'#687785','session':'#e6a23c','program':'#087f8c','wrong_program':'#c85a68'}
WORKLOADS=['deep_research','search_r1']
WN={'deep_research':'DeepResearch','search_r1':'Search-R1'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none',
                     'figure.dpi':140,'savefig.dpi':200,'axes.titleweight':'bold'})


def read_csv(path):
    rows=list(csv.DictReader(path.open()))
    for row in rows:
        for key,value in row.items():
            try:row[key]=float(value)
            except (ValueError,TypeError):pass
    return rows


def ci(values,seed=20260905):
    a=np.asarray(values,dtype=float)
    rng=np.random.default_rng(seed)
    boots=np.mean(a[rng.integers(0,len(a),size=(10000,len(a)))],axis=1)
    return {'mean':float(a.mean()),'low':float(np.percentile(boots,2.5)),
            'high':float(np.percentile(boots,97.5)),'n_independent_pairs':len(a)}


def save(fig,out,name):
    for suffix in ['png','pdf','svg']:fig.savefig(out/f'{name}.{suffix}',bbox_inches='tight',facecolor='white')
    plt.close(fig)


def offline_analysis(base,out):
    rows=read_csv(base/'offline/episode_metrics.csv')
    results=[]
    for w in WORKLOADS:
        for b in [10,20]:
            for k in [0,64,256]:
                subset=[r for r in rows if r['workload']==w and r['budget_gib']==b and r['interference']==k]
                episodes=sorted({r['episode_id'] for r in subset})
                by={(r['episode_id'],r['arm']):r for r in subset}
                for arm in ARMS:
                    pairids=sorted({r['pair_index'] for r in subset})
                    for comparator in ['history','session','wrong_program']:
                        if comparator==arm:continue
                        for metric,scale in [('byte_hit',100),('first_return_byte_hit',100),('mean_cpu_scan_mib',1)]:
                            differences={p:[] for p in pairids}
                            for eid in episodes:
                                r=by[eid,arm];v=(r[metric]-by[eid,comparator][metric])*scale
                                differences[r['pair_index']].append(v)
                            stats=ci([np.mean(differences[p]) for p in pairids])
                            results.append({'workload':w,'budget_gib':b,'interference':k,'arm':arm,
                                            'comparator':comparator,'metric':metric,**stats})
    write_csv(out/'offline_paired_effects.csv',results)
    means=[]
    for w in WORKLOADS:
        for b in [10,20]:
            for k in [0,64,256]:
                for arm in ARMS:
                    rr=[r for r in rows if r['workload']==w and r['budget_gib']==b and r['interference']==k and r['arm']==arm]
                    means.append({'workload':w,'budget_gib':b,'interference':k,'arm':arm,
                         **{key:float(np.mean([r[key] for r in rr])) for key in ['byte_hit','elastic_byte_hit','list_hit','first_return_byte_hit','mean_cpu_scan_mib','mean_max_shard_cpu_scan_mib','added_mib','resident_gpu_mib','fill_attainment']}})
    write_csv(out/'offline_means.csv',means)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey='row',layout='constrained')
    for row,w in enumerate(WORKLOADS):
        for col,b in enumerate([10,20]):
            ax=axes[row,col]
            for arm in ARMS:
                yy=[next(r['byte_hit']*100 for r in means if r['workload']==w and r['budget_gib']==b and r['interference']==k and r['arm']==arm) for k in [0,64,256]]
                ax.plot([0,64,256],yy,'o-',color=COLORS[arm],label=NAMES[arm],lw=2,ms=6)
            ax.set_title(f'{WN[w]} · {b} GiB pool')
            ax.set_xticks([0,64,256]);ax.grid(axis='y',alpha=.2)
            if col==0:ax.set_ylabel('Mean per-program byte hit rate (%)')
            if row==1:ax.set_xlabel('Interfering background requests after the prefix')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('Observed history is identical; continuation information changes residency',fontsize=16)
    save(fig,out,'01_cache_hit')

    fig,axes=plt.subplots(1,2,figsize=(12,5.1),layout='constrained')
    for ax,w in zip(axes,WORKLOADS):
        labels=[];positions=[]
        for i,comparator in enumerate(['history','session','wrong_program']):
            r=next(r for r in results if r['workload']==w and r['budget_gib']==20 and r['interference']==64 and r['arm']=='program' and r['comparator']==comparator and r['metric']=='byte_hit')
            ax.errorbar(r['mean'],i,xerr=[[r['mean']-r['low']],[r['high']-r['mean']]],fmt='o',color=COLORS[comparator],capsize=5,ms=8,lw=2)
            labels.append('vs '+NAMES[comparator]);positions.append(i)
            ax.annotate(f"{r['mean']:+.2f} pp",(r['mean'],i),xytext=(0,12),textcoords='offset points',ha='center',fontsize=10)
        ax.set_yticks(positions,labels);ax.invert_yaxis();ax.axvline(0,color='#555',lw=1,ls='--')
        ax.set_ylim(2.55,-.55);ax.set_xlabel('Program-aware byte hit gain (percentage points)');ax.grid(axis='x',alpha=.2)
        ax.set_title(f"{WN[w]} · {r['n_independent_pairs']} independent pairs")
    fig.suptitle('Value of continuation information · 20 GiB, 64 interfering requests',fontsize=15)
    fig.supxlabel('95% paired bootstrap CI; the two fork branches are resampled together',fontsize=10)
    save(fig,out,'02_information_ablation')

    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for ax,w in zip(axes,WORKLOADS):
        sample=[r for r in rows if r['workload']==w and r['budget_gib']==20 and r['interference']==64]
        by={(r['episode_id'],r['arm']):r for r in sample}
        pairs=sorted({r['pair_index'] for r in sample})
        # Correct-vs-swapped effect for both continuations in each indistinguishable-history pair.
        xy=[]
        for p in pairs:
            es=sorted({r['episode_id'] for r in sample if r['pair_index']==p})
            xy.append([(by[e,'program']['byte_hit']-by[e,'wrong_program']['byte_hit'])*100 for e in es])
        xy=np.array(xy)
        ax.scatter(xy[:,0],xy[:,1],color=COLORS['program'],alpha=.75,s=38,edgecolors='white',linewidth=.5)
        ax.axhline(0,color='#888',lw=1);ax.axvline(0,color='#888',lw=1);ax.grid(alpha=.12)
        ax.set_xlabel('P continues: correct minus swapped layout (pp)')
        ax.set_ylabel('Q continues: correct minus swapped layout (pp)')
        ax.set_title(f'{WN[w]} · {int(np.sum(np.all(xy>0,axis=1)))}/{len(xy)} pairs\nCorrect information helps in both branches', fontsize=12)
    fig.suptitle('Same prefix and cache state, two different continuation branches',fontsize=15)
    fig.supxlabel('20 GiB pool, 64 interfering requests; each point is one P/Q pair',fontsize=10)
    save(fig,out,'03_same_history_forks')
    return results,means


def live_analysis(base,out):
    reports=[];rows=[]
    suite=base/'live'
    for path in sorted(suite.glob('*/report.json')):
        rep=json.loads(path.read_text())
        if rep.get('calibration') or rep.get('smoke'):continue
        assert rep['valid']
        reports.append(rep)
        rows.extend(json.loads(s) for s in path.with_name('requests.jsonl').read_text().splitlines())
    if not reports:return None
    expected=18
    if len(reports)!=expected:raise RuntimeError(f'Incomplete live suite: {len(reports)}/{expected}; no final live figures')
    stats=[]
    for w in WORKLOADS:
        for arm in ARMS[:3]:
            runs=[r for r in reports if r['workload']==w and r['arm']==arm]
            assert len(runs)==3 and len({r['replicate'] for r in runs})==3
            for phase in ['continuation','unloaded','open_loop']:
                rr=[r for r in rows if r['workload']==w and r['arm']==arm and r['phase']==phase]
                a=np.array([r['latency_ms'] for r in rr])
                stats.append({'workload':w,'arm':arm,'phase':phase,'requests':len(rr),'rps':runs[0]['rps'],
                        'mean_ms':float(a.mean()),**{f'p{p}_ms':float(np.percentile(a,p)) for p in [50,90,95,99]},
                        'max_send_lag_ms':max(r['send_lag_ms'] for r in rr)})
    write_csv(out/'live_latency.csv',stats)
    effects=[]
    for w in WORKLOADS:
        for phase in ['continuation','unloaded','open_loop']:
            for comparator in ['history','session']:
                for quantile in [50,95,99]:
                    differences=[]
                    for p in range(6):
                        values={}
                        for arm in ['program',comparator]:
                            rr=[r['latency_ms'] for r in rows if r['workload']==w and r['pair_index']==p and r['phase']==phase and r['arm']==arm]
                            values[arm]=np.percentile(rr,quantile)
                        differences.append(values['program']-values[comparator])
                    effects.append({'workload':w,'phase':phase,'comparator':comparator,'quantile':quantile,**ci(differences)})
    write_csv(out/'live_pair_quantile_effects.csv',effects)
    costs=[]
    for w in WORKLOADS:
        for arm in ARMS[:3]:
            ee=[e for r in reports if r['workload']==w and r['arm']==arm for e in r['episodes']]
            costs.append({'workload':w,'arm':arm,'episodes_including_repeats':len(ee),
                          'mean_migration_ms':float(np.mean([e['move']['total_ms'] for e in ee])),
                          'mean_added_mib':float(np.mean([e['move']['added_gpu_bytes']/2**20 for e in ee])),
                          'mean_continuation_ms':float(np.mean([e['continuation']['wall_s']*1000 for e in ee])),
                          'mean_continuation_including_move_ms':float(np.mean([e['continuation_including_move_s']*1000 for e in ee]))})
    write_csv(out/'live_migration.csv',costs)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,w in enumerate(WORKLOADS):
        for j,phase in enumerate(['unloaded','open_loop']):
            ax=axes[i,j]
            for arm in ARMS[:3]:
                r=next(r for r in stats if r['workload']==w and r['arm']==arm and r['phase']==phase)
                ax.plot([50,90,95,99],[r[f'p{p}_ms'] for p in [50,90,95,99]],'o-',label=NAMES[arm],color=COLORS[arm],lw=2)
            ax.set_title(f"{WN[w]} · {'one outstanding request' if phase=='unloaded' else str(round(r['rps'],2))+' requests/s'}")
            ax.set_xticks([50,90,95,99],['P50','P90','P95','P99']);ax.set_ylabel('Response latency (ms)');ax.grid(axis='y',alpha=.2)
    axes[0,0].legend(loc='upper left',fontsize=9,frameon=True)
    fig.suptitle('Measured on 4 × A800 · identical Faiss FIFO executor and fixed layouts',fontsize=15)
    fig.supxlabel('Open-loop: 300-request windows; 6 P/Q pairs × 3 runs per workload. Paired P99 intervals are in the report.',fontsize=9)
    save(fig,out,'04_tail_latency')

    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for ax,w in zip(axes,WORKLOADS):
        for arm in ARMS[:3]:
            rr=np.sort([r['latency_ms'] for r in rows if r['workload']==w and r['arm']==arm and r['phase']=='open_loop'])
            survival=1-np.arange(len(rr))/len(rr)
            ax.step(rr,survival,where='post',color=COLORS[arm],label=NAMES[arm],lw=1.8)
        ax.set_yscale('log');ax.set_ylim(.001,1);ax.set_xlabel('Open-loop response latency (ms)');ax.set_ylabel('Fraction of requests above latency');ax.set_title(WN[w]);ax.grid(alpha=.2)
    axes[0].legend(loc='upper right',fontsize=9,frameon=True)
    fig.suptitle('Tail distribution · arrivals follow the same fixed-rate schedule',fontsize=15)
    fig.supxlabel('Open-loop: 300-request windows; 6 P/Q pairs × 3 runs per workload. Paired P99 intervals are in the report.',fontsize=9)
    save(fig,out,'05_latency_survival')

    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for ax,w in zip(axes,WORKLOADS):
        for i,arm in enumerate(ARMS[:3]):
            r=next(r for r in costs if r['workload']==w and r['arm']==arm)
            ax.bar(i,r['mean_continuation_ms'],color=COLORS[arm],width=.6)
            ax.bar(i,r['mean_migration_ms'],bottom=r['mean_continuation_ms'],color=COLORS[arm],hatch='///',alpha=.45,width=.6)
        ax.set_xticks(range(3),['History LFU','Session','Program-aware']);ax.set_ylabel('Mean serial suffix + update time (ms)');ax.set_title(WN[w]);ax.grid(axis='y',alpha=.15)
    fig.suptitle('Does the gain repay migration? Solid: serial suffix; hatched: layout update',fontsize=14)
    fig.supxlabel('Measured layout update + one serial suffix execution; selector CPU cost is reported separately',fontsize=10)
    save(fig,out,'06_migration_amortization')
    write_json(out/'live_acceptance.json',{'valid':True,'fresh_process_runs':len(reports),'measured_requests':len(rows),
       'independent_pairs_per_workload':6,'replicates':3,'top5_correctness':'all measured requests compared against CPU IVF top-5 IDs',
       'scope':'fixed-layout timing repeats; P99 is conditional on this held-out subset, not 10800 independent programs'})
    return stats,costs


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args()
    out=a.base/'analysis';out.mkdir(exist_ok=True)
    offline_analysis(a.base,out)
    live_analysis(a.base,out)
    print('ANALYSIS_WRITTEN',out)

if __name__=='__main__':main()
