#!/usr/bin/env python3
"""Independent causal-integrity, budget, and frozen-metric checks."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from offline import Experiment, GIB, digest, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args()
    base=a.base;directory=base/'offline'
    cfg=json.loads((directory/'frozen_config.json').read_text());exp=Experiment(cfg)
    episodes=json.loads((directory/'episodes.json').read_text())
    rows=list(csv.DictReader((directory/'episode_metrics.csv').open()))
    by={(r['episode_id'],r['arm']):r for r in rows}
    pins=list(exp.pinned);max_error=0;max_added=0;max_resident=0
    for e in episodes:
        for arm,layout in e['layouts'].items():
            hitset=set(layout)|exp.pinned;total=hit=0
            # Scalar accumulation deliberately differs from the production vectorized metric.
            for q in e['future_queries']:
                for i in exp.probes[q]:
                    total+=int(exp.payload[i])
                    if int(i) in hitset:hit+=int(exp.payload[i])
            max_error=max(max_error,abs(hit/total-float(by[e['episode_id'],arm]['byte_hit'])))
            added=set(layout)-set(e['common_resident'])
            for s in range(4):
                used=sum(int(exp.gpu_bytes[i]) for i in layout if exp.owner[i]==s)
                incoming=sum(int(exp.gpu_bytes[i]) for i in added if exp.owner[i]==s)
                assert used<=int(e['budget_gib']*GIB/4*cfg['payload_fill_fraction'])
                assert incoming<=cfg['migration_cap_gib']*GIB/4
                max_added=max(max_added,incoming);max_resident=max(max_resident,used)
    assert max_error<1e-12
    grouped={}
    for e in episodes:grouped.setdefault((e['workload'],e['pair_index'],e['budget_gib'],e['interference']),[]).append(e)
    different=0
    for key,pair in grouped.items():
        assert len(pair)==2
        l,r=pair
        assert l['common_state_digest']==r['common_state_digest']
        assert l['common_resident']==r['common_resident']
        assert l['layouts']['session']==r['layouts']['session']
        assert l['layouts']['history']==r['layouts']['history']
        assert l['layouts']['program']==r['layouts']['wrong_program']
        assert r['layouts']['program']==l['layouts']['wrong_program']
        different+=l['layouts']['program']!=r['layouts']['program']
    selected=json.loads((directory/'chosen_history.json').read_text())
    mutation=[];overlaps={}
    for w in exp.programs:
        l,r=exp.pairs(w,'test')[0]
        def decide():
            history=exp.history(w,l,r,64)
            score=exp.history_score(history,selected[w]);common,_=exp.select(score,None,20)
            return history,common,exp.select(score,exp.footprint(exp.programs[w][l]['prefix']),20,common)[0]
        before=decide()
        for pid in exp.splits[w]['test']:
            pr=exp.programs[w][pid]
            pr['suffix']=[0,1,2,3]*3
            for event in pr['events'][cfg['prefix_events'][w]:]:event[:]=[0]
        assert before==decide()
        mutation.append(w)
        pristine=Experiment(cfg)
        bg=set(q for pid in pristine.splits[w]['background'] for event in pristine.programs[w][pid]['events'] for q in event)
        future=set(q for pid in pristine.splits[w]['test'] for q in pristine.programs[w][pid]['suffix'])
        overlaps[w]={'unique_background_query_strings':len(bg),'unique_test_suffix_query_strings':len(future),'exact_query_overlap':len(bg&future)}
    result={'valid':True,'episode_arm_metrics_recomputed':len(rows),'max_hit_error':max_error,
            'fork_pairs':len(grouped),'pairs_with_distinct_program_layouts':different,
            'common_history_cache_and_masked_layout_identical':True,'wrong_labels_exactly_swap_layouts':True,
            'test_suffix_mutation_does_not_change_decisions':mutation,
            'max_added_bytes_per_gpu':max_added,'max_resident_bytes_per_gpu':max_resident,
            'background_test_query_overlap':overlaps}
    write_json(base/'validation.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
