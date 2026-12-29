#!/usr/bin/env python3
"""Post-hoc finite-window queue diagnostic; never changes the offered load."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from analyze import plt, save, COLORS, NAMES, WN
from offline import write_csv, write_json

p = argparse.ArgumentParser()
p.add_argument('--base', type=Path, required=True)
a = p.parse_args()
out = a.base / 'analysis'
traces = {}
for r in csv.DictReader((out / 'live_decomposition_requests.csv').open()):
    if r['phase'] == 'open_loop':
        traces[(r['episode_id'], r['arm'], int(r['replicate']), int(r['ordinal']))] = float(r['queue_ms'])
rows = []
series = defaultdict(list)
for path in sorted((a.base / 'live').glob('*/report.json')):
    report = json.loads(path.read_text())
    assert report['valid']
    episodes = defaultdict(list)
    for line in path.with_name('requests.jsonl').open():
        r = json.loads(line)
        if r['phase'] == 'open_loop':
            episodes[r['episode_id']].append(r)
    for eid, requests in episodes.items():
        requests.sort(key=lambda r: r['ordinal'])
        assert len(requests) == 300
        arm, replicate, workload = report['arm'], report['replicate'], report['workload']
        queues = np.array([traces[eid, arm, replicate, r['ordinal']] for r in requests])
        last_arrival = requests[-1]['planned_ns']
        pending = sum(r['complete_ns'] > last_arrival for r in requests)
        drain_ms = (max(r['complete_ns'] for r in requests) - last_arrival) / 1e6
        rows.append({'workload': workload, 'arm': arm, 'replicate': replicate,
                     'episode_id': eid, 'pair_index': requests[0]['pair_index'],
                     'branch': requests[0]['branch'], 'rps': report['rps'],
                     'mean_first_50_queue_ms': float(queues[:50].mean()),
                     'mean_last_50_queue_ms': float(queues[-50:].mean()),
                     'last_minus_first_queue_ms': float(queues[-50:].mean() - queues[:50].mean()),
                     'outstanding_at_last_planned_arrival': pending,
                     'drain_after_last_planned_arrival_ms': drain_ms})
        series[workload, arm].append(queues.reshape(30, 10).mean(axis=1))
write_csv(out / 'open_loop_window_diagnostics.csv', rows)
summary = []
fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
for ax, workload in zip(axes, WN):
    for arm in ['history', 'session', 'program']:
        values = np.array(series[workload, arm])
        assert values.shape == (36, 30)
        ax.plot(np.arange(30) * 10 + 5.5, values.mean(axis=0), color=COLORS[arm],
                label=NAMES[arm], lw=2)
        rr = [r for r in rows if r['workload'] == workload and r['arm'] == arm]
        summary.append({'workload': workload, 'arm': arm, 'episode_runs': len(rr),
                        **{k: float(np.mean([r[k] for r in rr])) for k in [
                            'mean_first_50_queue_ms', 'mean_last_50_queue_ms',
                            'last_minus_first_queue_ms', 'outstanding_at_last_planned_arrival',
                            'drain_after_last_planned_arrival_ms']}})
    ax.set_title(WN[workload])
    ax.set_xlabel('Request position within the fixed 300-request window')
    ax.set_ylabel('Mean measured server queue time (ms)')
    ax.grid(alpha=.2)
    ax.set_ylim(bottom=0)
axes[0].legend(loc='lower left',fontsize=9,frameon=True)
fig.suptitle('Queue growth diagnostic: finite-window tails need not be stationary', fontsize=15)
fig.supxlabel('Means over 12 Programs × 3 runs; each point averages 10 consecutive requests',fontsize=9)
save(fig, out, '11_queue_evolution')
write_csv(out / 'open_loop_window_summary.csv', summary)
write_json(out / 'queue_diagnostic_method.json', {
    'status': 'post-hoc diagnostic; no offered-rate or episode changes',
    'measurement': 'Native server queue time; pending requests and drain after the final planned arrival',
    'interpretation': 'A positive queue trend can indicate overload within some episodes. These are finite 300-request-window percentiles, not a steady-state SLO claim.',
    'aggregation': '12 Programs, each three fresh-process runs, equally weighted; 10-request bins for visualization'})
print('QUEUE_DIAGNOSTIC_COMPLETE')
