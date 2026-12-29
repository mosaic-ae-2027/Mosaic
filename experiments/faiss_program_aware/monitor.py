#!/usr/bin/env python3
"""Read-only resource monitor; identifies competing GPU processes without touching them."""
import argparse
import json
from pathlib import Path
import subprocess
import time
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();base=a.base.resolve()
while not (base/'pipeline_state.json').exists():time.sleep(.1)
with (base/'resource_samples.jsonl').open('a') as log:
 while True:
  state=json.loads((base/'pipeline_state.json').read_text())
  suite=json.loads((base/'suite_state.json').read_text()) if (base/'suite_state.json').exists() else {}
  allowed=suite.get('child_pid');row={'ts':time.time(),'pipeline_stage':state.get('active'),'run':suite.get('active'),'expected_gpu_pid':allowed}
  for key,cmd in {'gpu':['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,clocks.current.sm,clocks.current.memory,power.draw','--format=csv,noheader,nounits'],
                  'processes':['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid','--format=csv,noheader,nounits']}.items():
   r=subprocess.run(cmd,capture_output=True,text=True,timeout=15);row[key]=r.stdout.strip();row[key+'_exit']=r.returncode
  pids={int(line.split(',')[0].strip()) for line in row['processes'].splitlines() if line.split(',')[0].strip().isdigit()}
  row['unexpected_gpu_pids']=sorted(pids-({allowed} if allowed else set()))
  row['meminfo']={k.strip():v.strip() for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines()) if k in ['MemAvailable','MemFree','SwapFree']}
  log.write(json.dumps(row,separators=(',',':'))+'\n');log.flush()
  if state.get('valid') or state.get('error'):break
  time.sleep(30)
