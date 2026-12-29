#!/usr/bin/env python3
"""Time only layout selection, after GPU experiments, against frozen layouts."""
import argparse
import json
from pathlib import Path
import time
import platform
import numpy as np
from offline import Experiment, write_csv, write_json, digest
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args()
cfg=json.loads((a.base/'offline/frozen_config.json').read_text());exp=Experiment(cfg)
chosen=json.loads((a.base/'offline/chosen_history.json').read_text())
episodes=json.loads((a.base/'offline/live_episodes.json').read_text());rows=[];reference_rows=[]
for e in episodes:
 w=e['workload'];left,right=exp.pairs(w,'test')[e['pair_index']]
 hs=exp.history_score(exp.history(w,left,right,e['interference']),chosen[w])
 pf={p:exp.footprint(exp.programs[w][p]['prefix']) for p in [left,right]}
 for arm in ['history','session','program']:
  feature=None if arm=='history' else pf[left]+pf[right] if arm=='session' else pf[e['program_id']]
  previous=None if arm=='history' else e['common_resident']
  for optimized in [False,True]:
   # Conversion is included in the measurement. Membership semantics are identical.
   def once():return exp.select(hs,feature,e['budget_gib'],set(previous) if optimized and previous is not None else previous)[0]
   assert once()==e['layouts'][arm]
   elapsed=[];repetitions=10 if optimized else 3
   for repeat in range(repetitions):
    begin=time.perf_counter_ns();value=once();elapsed.append((time.perf_counter_ns()-begin)/1e6)
    assert value==e['layouts'][arm]
   record={'workload':w,'episode_id':e['episode_id'],'pair_index':e['pair_index'],'branch':e['branch'],'arm':arm,
           'repetitions':repetitions,'membership':'set' if optimized else 'list',
           'mean_selection_ms':float(np.mean(elapsed)),'median_selection_ms':float(np.median(elapsed)),
           'p95_selection_ms':float(np.percentile(elapsed,95))}
   (rows if optimized else reference_rows).append(record)
write_csv(a.base/'analysis/selection_cost_reference.csv',reference_rows)
write_csv(a.base/'analysis/selection_cost.csv',rows)
write_json(a.base/'analysis/selection_cost_method.json',{'scope':'Python layout selector only, with pre-maintained history score and footprint arrays. Does not include rebuilding history counters from a trace.',
    'timing':'10 repeats using set membership (including set construction), plus 3 repeats of original list membership, after GPU suite; standalone serial decision cost estimate, not injected into request timing',
    'python':platform.python_version(),'numpy':np.__version__,
    'all_layouts_exactly_reproduced':True,'code_digest':digest(Path(__file__).read_text())})
print('SELECTION_COST_COMPLETE',flush=True)
