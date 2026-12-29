#!/usr/bin/env python3
"""Read-only audit of completed windows while the GPU experiment continues."""
import argparse,json,os
from pathlib import Path
audit_cpus=sorted(os.sched_getaffinity(0))[:-8][:2]
if not audit_cpus:raise RuntimeError("Run audit after the GPU suite: no CPU outside benchmark affinity available")
os.sched_setaffinity(0,audit_cpus)
from prepare import Experiment

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();base=a.base.resolve()
    state=json.loads((base/'suite_state.json').read_text());active=state['active']
    if not active:
        print(json.dumps({'suite_valid':state['valid'],'completed':state['completed']}));return
    folder=base/('calibration' if active in ['deep_research','search_r1'] else 'live')/active
    completed=folder/'episodes_completed.json'
    if not completed.exists():print(json.dumps({'active':active,'phase':'initialization'}));return
    windows=json.loads(completed.read_text());done={(e['episode_id'],e['arm']) for e in windows}
    cfg=json.loads((base/'offline/frozen_config.json').read_text());exp=Experiment(cfg)
    eps={e['episode_id']:e for fn in ['live_episodes.json','calibration_episodes.json'] for e in json.loads((base/'offline'/fn).read_text())}
    refs=json.loads((folder/'references.json').read_text());rows={}
    for line in (folder/'requests.jsonl').open():
        try:r=json.loads(line)
        except json.JSONDecodeError:continue
        if (r['episode_id'],r['arm']) not in done:continue
        assert set(r['result_ids'])==set(refs[str(r['query_index'])])
        key=f"{r['episode_id']}:{r['arm']}:{r['phase']}:{r['ordinal']}"
        assert key not in rows;rows[key]=r
    seen=set()
    for path in (folder/'traces').glob('*.jsonl'):
        for line in path.open():
            try:t=json.loads(line)
            except json.JSONDecodeError:continue
            key=t['source_id']
            if key not in rows:continue
            assert key not in seen;seen.add(key);r=rows[key];e=eps[r['episode_id']]
            target=e['common_resident'] if r['phase']=='warm_common' else e['layouts'][r['arm']]
            resident=set(target)|exp.pinned;probes=exp.probes[r['query_index']];search=t['search']
            assert set(search['probed_list_ids'])==set(map(int,probes)),key
            assert search['gpu_probe_count']==sum(int(i) in resident for i in probes),key
            assert search['pool_total_bytes']==20*2**30 and search['probe_count']==512
            assert not search['loaded_list_ids'] and not search['evicted_list_ids']
            assert t['scheduler']['scheduler_type']=='FifoScheduler'
    assert seen==set(rows),('missing_completed_traces',len(set(rows)-seen))
    print(json.dumps({'active':active,'completed_episode_arm_windows':len(done),'verified_completed_request_rows':len(rows),'valid':True,'suite_completed':state['completed']}))
if __name__=='__main__':main()
