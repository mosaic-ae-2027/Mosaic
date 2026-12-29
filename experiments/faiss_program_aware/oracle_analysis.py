#!/usr/bin/env python3
"""Hindsight best fixed candidate reference: evaluation only, never policy input."""
import argparse
import csv
from pathlib import Path
import numpy as np
from analyze import plt,save,ci,WN,COLORS
from offline import write_csv,write_json
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();out=a.base/'analysis'
rows=list(csv.DictReader((a.base/'offline/episode_metrics.csv').open()));results=[];pairrows=[]
for w in WN:
 for budget in [10,20]:
  for interference in [0,64,256]:
   rr=[r for r in rows if r['workload']==w and int(r['budget_gib'])==budget and int(r['interference'])==interference]
   by={(int(r['pair_index']),int(r['branch']),r['arm']):float(r['byte_hit']) for r in rr}
   gains=[]
   for pair in sorted({int(r['pair_index']) for r in rr}):
    candidates={'history':(by[pair,0,'history']+by[pair,1,'history'])/2,
                'session':(by[pair,0,'session']+by[pair,1,'session'])/2,
                'layout_P':(by[pair,0,'program']+by[pair,1,'wrong_program'])/2,
                'layout_Q':(by[pair,0,'wrong_program']+by[pair,1,'program'])/2}
    aware=(by[pair,0,'program']+by[pair,1,'program'])/2;best=max(candidates,key=candidates.get)
    gain=(aware-candidates[best])*100;gains.append(gain)
    pairrows.append({'workload':w,'budget_gib':budget,'interference':interference,'pair_index':pair,
                     'best_fixed_candidate':best,'best_fixed_byte_hit':candidates[best],
                     'program_byte_hit':aware,'gain_pp':gain,**{f'{k}_byte_hit':v for k,v in candidates.items()}})
   results.append({'workload':w,'budget_gib':budget,'interference':interference,**ci(gains),
                   'positive_pairs':sum(g>0 for g in gains)})
write_csv(out/'best_fixed_candidate_pairs.csv',pairrows);write_csv(out/'best_fixed_candidate_effect.csv',results)
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
for ax,w in zip(axes,WN):
 rr=[r for r in pairrows if r['workload']==w and r['budget_gib']==20 and r['interference']==64]
 stats=next(r for r in results if r['workload']==w and r['budget_gib']==20 and r['interference']==64)
 gains=sorted(r['gain_pp'] for r in rr)
 ax.bar(range(len(gains)),gains,color=[COLORS['program'] if v>0 else COLORS['wrong_program'] for v in gains],width=.85)
 ax.axhline(0,color='#666',lw=1);ax.axhline(stats['mean'],color='#222',lw=1.3,ls='--')
 ax.set_title(f"{WN[w]} · {stats['positive_pairs']}/{len(gains)} pairs positive")
 ax.set_xlabel('Independent P/Q pairs, sorted by gain');ax.set_ylabel('Program-aware gain over best fixed candidate (pp)');ax.grid(axis='y',alpha=.15)
 ax.text(.02,.98,f"Mean {stats['mean']:+.2f} pp\n95% CI [{stats['low']:.2f}, {stats['high']:.2f}]",ha='left',va='top',transform=ax.transAxes,bbox={'facecolor':'white','edgecolor':'none','alpha':.85})
fig.suptitle('Can hindsight choose one fixed layout that serves both continuation branches?',fontsize=15)
fig.supxlabel('20 GiB, K=64; reference chooses among LFU, masked, P-layout, Q-layout using suffix outcomes',fontsize=10)
save(fig,out,'09_best_fixed_candidate')
write_json(out/'best_fixed_candidate_method.json',{'scope':'Hindsight evaluation reference only; uses suffix outcomes to choose one of four already-frozen candidate layouts per pair. It cannot change its chosen layout between P-continues and Q-continues worlds.',
 'not_a_policy':'No suffix outcomes enter actual history, layout generation, calibration, live subset selection or GPU execution.',
 'not_global_optimality':'This is the best of FOUR candidates, not the optimum over all feasible resident sets.',
 'registered_after_primary_offline_results':True})
print('BEST_FIXED_CANDIDATE_ANALYSIS_COMPLETE')

# A transparent sensitivity projection from the measured correct/swapped layouts.
means=list(csv.DictReader((out/'offline_means.csv').open()));sensitivity=[]
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
for ax,w in zip(axes,WN):
 values={arm:float(next(r for r in means if r['workload']==w and r['budget_gib']=='20' and r['interference']=='64' and r['arm']==arm)['byte_hit'])*100 for arm in ['history','session','program','wrong_program']}
 accuracy=np.linspace(0,1,101);expected=accuracy*values['program']+(1-accuracy)*values['wrong_program']
 threshold=(values['session']-values['wrong_program'])/(values['program']-values['wrong_program'])
 ax.plot(accuracy*100,expected,color=COLORS['program'],lw=2.5,label='Correct/swapped layout mixture')
 ax.axhline(values['session'],color=COLORS['session'],ls='--',lw=1.8,label='Session, liveness masked')
 ax.axhline(values['history'],color=COLORS['history'],ls=':',lw=1.8,label='History LFU')
 ax.axvline(threshold*100,color='#aaa',ls=':',lw=1)
 ax.annotate(f'{threshold*100:.1f}% to match masked',xy=(threshold*100,values['session']),xytext=(5,10),textcoords='offset points',fontsize=9)
 ax.set_title(WN[w]);ax.set_xlabel('Hypothetical independent liveness accuracy (%)');ax.set_ylabel('Expected per-program byte hit rate (%)');ax.grid(alpha=.15)
 sensitivity.append({'workload':w,'accuracy_to_match_session':threshold,**{k+'_hit_percent':v for k,v in values.items()}})
axes[0].legend(loc='upper left',fontsize=9,frameon=True)
fig.suptitle('Derived sensitivity: how accurate must continuation information be?',fontsize=15)
fig.supxlabel('Independent label flips over the frozen correct/swapped layouts; production signal accuracy was NOT measured',fontsize=9)
save(fig,out,'10_liveness_accuracy_projection');write_csv(out/'liveness_accuracy_projection.csv',sensitivity)
