#!/usr/bin/env python3
import argparse,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();b=a.base
state=json.loads((b/'pipeline_state.json').read_text());suite=json.loads((b/'suite_state.json').read_text()) if (b/'suite_state.json').exists() else {}
name=suite.get('active');d=b/('calibration' if name in ['deep_research','search_r1'] else 'live')/str(name)
def tail_json(path):
 if not path.exists():return None
 with path.open('rb') as f:
  f.seek(max(0,path.stat().st_size-20000));chunk=f.read()
 for line in reversed(chunk.splitlines()):
  try:return json.loads(line)
  except (json.JSONDecodeError,UnicodeDecodeError):pass
 return None
completed=json.loads((d/'episodes_completed.json').read_text()) if (d/'episodes_completed.json').exists() else []
traces=sorted((d/'traces').glob('*.jsonl'));last=tail_json(traces[-1]) if traces else None
sample=tail_json(b/'resource_samples.jsonl')
print(json.dumps({'utc':time.strftime('%H:%M:%S',time.gmtime()),'stage':state.get('active'),'valid':state.get('valid'),
 'run':name,'formal_runs_done':len(list((b/'live').glob('*/report.json'))),'episodes_done':len(completed),
 'latest_request':last.get('source_id') if last else None,
 'unexpected_gpu_pids':sample.get('unexpected_gpu_pids') if sample else None,
 'error':state.get('error') or suite.get('error')},ensure_ascii=False))
