#!/usr/bin/env python3
"""Measured latency decomposition and a clearly labeled lead-time projection."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from analyze import plt,save,COLORS,WN,NAMES
from offline import write_csv
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();out=a.base/'analysis'
rows=list(csv.DictReader((out/'live_decomposition_requests.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
parts=['Driver send lag','Server queue','Batch search','Other server work','Client overhead']
colors=['#b4b9c0','#eeab4e','#087f8c','#92b8c6','#ded5c9'];summary=[]
for ax,w in zip(axes,WN):
 for i,arm in enumerate(['history','session','program']):
  rr=[r for r in rows if r['workload']==w and r['arm']==arm and r['phase']=='open_loop']
  value={key:float(np.mean([float(r[key]) for r in rr])) for key in ['send_lag_ms','queue_ms','search_ms','server_total_ms','client_total_ms']}
  components=[value['send_lag_ms'],value['queue_ms'],value['search_ms'],value['server_total_ms']-value['queue_ms']-value['search_ms'],value['client_total_ms']-value['send_lag_ms']-value['server_total_ms']]
  assert min(components)>-.1,components
  bottom=0
  for j,(name,color,v) in enumerate(zip(parts,colors,components)):
   ax.bar(i,max(0,v),bottom=bottom,color=color,label=name if i==0 else None,width=.62);bottom+=max(0,v)
  summary.append({'workload':w,'arm':arm,**value})
 ax.set_title(WN[w]);ax.set_xticks(range(3),['History LFU','Session','Program-aware']);ax.set_ylabel('Mean response latency (ms)');ax.grid(axis='y',alpha=.15)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
fig.suptitle('Measured mean latency decomposition · components are additive means',fontsize=15)
save(fig,out,'07_latency_decomposition');write_csv(out/'live_decomposition_means.csv',summary)
selection=list(csv.DictReader((out/'selection_cost.csv').open()));select={(r['episode_id'],r['arm']):float(r['median_selection_ms']) for r in selection}
episodes=[]
for path in (a.base/'live').glob('*/report.json'):
 report=json.loads(path.read_text())
 episodes.extend({'workload':report['workload'],**e} for e in report['episodes'])
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained');projected=[]
lead=np.array([0,10,25,50,75,100,150,200,300])
for ax,w in zip(axes,WN):
 means={}
 for arm in ['history','session','program']:
  rr=[e for e in episodes if e['workload']==w and e['arm']==arm]
  means[arm]=[float(np.mean([e['continuation']['wall_s']*1000+(0 if arm=='history' else max(0,select[e['episode_id'],arm]+e['move']['total_ms']-l)) for e in rr])) for l in lead]
 for arm in ['session','program']:
  change=100*(1-np.array(means[arm])/means['history'])
  ax.plot(lead,change,'o-',color=COLORS[arm],label=NAMES[arm],lw=2)
  for l,v in zip(lead,change):projected.append({'workload':w,'arm':arm,'hypothetical_lead_ms':int(l),'projected_reduction_percent':float(v)})
 ax.axhline(0,color='#888',lw=1,ls='--');ax.set_title(WN[w]);ax.set_xlabel('Hypothetical time between hint and next query (ms)');ax.set_ylabel('Projected serial suffix reduction vs LFU (%)');ax.grid(alpha=.15)
axes[0].legend(loc='lower right',fontsize=9,frameon=True)
fig.suptitle('Derived projection: earlier hints can hide selection and migration',fontsize=15)
fig.supxlabel('Ideal overlap projection, not measured concurrency; LFU keeps its layout with no hint-handling cost',fontsize=9)
save(fig,out,'08_lead_time_projection');write_csv(out/'lead_time_projection.csv',projected)
print('EXTRA_FIGURES_COMPLETE')
