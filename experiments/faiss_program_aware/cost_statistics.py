#!/usr/bin/env python3
"""Paired uncertainty for actual suffix costs and explicitly estimated serial costs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from offline import write_csv, write_json

p = argparse.ArgumentParser()
p.add_argument('--base', type=Path, required=True)
a = p.parse_args()
out = a.base / 'analysis'
selection = {(r['episode_id'], r['arm']): float(r['median_selection_ms'])
             for r in csv.DictReader((out / 'selection_cost.csv').open())}
reports = [json.loads(p.read_text()) for p in (a.base / 'live').glob('*/report.json')]
assert len(reports) == 18 and all(r['valid'] for r in reports)
rows = []
for workload in ['deep_research', 'search_r1']:
    for definition in ['measured_move_and_suffix', 'estimated_serial', 'estimated_vs_noop_free_lfu']:
        values = {arm: np.full((6, 3, 2), np.nan) for arm in ['history', 'program']}
        for report in reports:
            arm = report['arm']
            if report['workload'] != workload or arm not in values:
                continue
            for e in report['episodes']:
                value = e['continuation']['wall_s'] * 1000 + e['move']['total_ms']
                if definition != 'measured_move_and_suffix':
                    value += selection[e['episode_id'], arm]
                if definition == 'estimated_vs_noop_free_lfu' and arm == 'history':
                    value = e['continuation']['wall_s'] * 1000
                values[arm][e['pair_index'], report['replicate'], e['branch']] = value
        assert all(np.isfinite(v).all() for v in values.values())
        rng = np.random.default_rng(20260905)
        pairs = rng.integers(0, 6, size=(10000, 6))
        runs = rng.integers(0, 3, size=(10000, 3))
        boots = {arm: v[pairs[:, :, None], runs[:, None, :], :].mean(axis=(1, 2, 3))
                 for arm, v in values.items()}
        reduction = 100 * (1 - boots['program'] / boots['history'])
        delta = boots['program'] - boots['history']
        h, pg = values['history'].mean(), values['program'].mean()
        rows.append({'workload': workload, 'definition': definition,
                     'history_mean_ms': float(h), 'program_mean_ms': float(pg),
                     'program_minus_history_ms': float(pg - h),
                     'delta_ci_low_ms': float(np.percentile(delta, 2.5)),
                     'delta_ci_high_ms': float(np.percentile(delta, 97.5)),
                     'reduction_percent': float(100 * (1 - pg / h)),
                     'reduction_ci_low_percent': float(np.percentile(reduction, 2.5)),
                     'reduction_ci_high_percent': float(np.percentile(reduction, 97.5))})
write_csv(out / 'paired_continuation_costs.csv', rows)
write_json(out / 'cost_bootstrap_method.json', {
    'resampling': '10000 paired draws of 6 Program pairs and 3 run-level blocks, keeping both branches together',
    'measured_endpoint': 'Measured incremental layout update plus one serial execution of the real suffix query sequence; no selection CPU time',
    'estimated_endpoints': 'Add separately measured median selector time, conditionally treated as fixed; noop-free LFU may skip both selection and the no-change update',
    'limits': 'These are retrieval component costs, not a complete agent-task trace. Estimated CIs do not include independent selector-timing uncertainty.'})
print('COST_BOOTSTRAP_COMPLETE')
