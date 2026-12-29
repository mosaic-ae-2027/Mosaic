#!/usr/bin/env python3
"""Capture run prerequisites and verify the native OpenMP worker setting."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import numpy as np
import matplotlib
from offline import ROOT,write_json
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();base=a.base.resolve();base.mkdir(parents=True,exist_ok=True)
config=json.loads((Path(__file__).parent/'experiment.json').read_text());legacy=ROOT/config['legacy_microbench']
legacy_config=json.loads((legacy/'v3/config/experiment.json').read_text())
index=Path(legacy_config['artifacts']['index_path']);st=index.stat();before={'path':str(index),'size':st.st_size,'mtime_ns':st.st_mtime_ns,'inode':st.st_ino}
if (base/'index_stat_before.json').exists():assert json.loads((base/'index_stat_before.json').read_text())==before
else:write_json(base/'index_stat_before.json',before)
if not (base/'environment.json').exists():
 info={'platform':platform.platform(),'python_offline':platform.python_version()}
 for name,cmd in {'gpu':['nvidia-smi','--query-gpu=index,name,driver_version,memory.total,power.limit','--format=csv'],'cpu':['lscpu'],'legacy_commit':['git','-C',str(legacy.parent),'rev-parse','HEAD'],'root_commit':['git','rev-parse','HEAD']}.items():
  r=subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True);info[name]=r.stdout
 write_json(base/'environment.json',info)
if not (base/'analysis_software.json').exists():write_json(base/'analysis_software.json',{'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__})
diag=base/'omp_diagnostics'
if not (diag/'validation.json').exists():
 if diag.exists() and list(diag.iterdir()):raise RuntimeError('Inspect incomplete OMP diagnostics before retrying')
 diag.mkdir(exist_ok=True)
 r=subprocess.run(['bash',str(Path(__file__).parent/'diagnostics/run.sh'),str(diag)],cwd=ROOT,check=True,capture_output=True,text=True)
 (diag/'stdout.log').write_text(r.stdout+r.stderr)
 results={}
 for path in diag.glob('native_env*.jsonl'):
  rows=[json.loads(s) for s in path.read_text().splitlines()];workers=[r for r in rows if r['pid']!=r['caller_tid']]
  results[path.stem]={'worker_regions':len(workers),'worker_actual_teams':sorted({r['actual_team'] for r in workers}),'worker_parent_max':sorted({r['parent_max'] for r in workers}),'worker_tids':sorted({r['caller_tid'] for r in workers})}
 good=results.get('native_env4',{}).get('worker_actual_teams')==[4] and results['native_env4']['worker_regions']>=4
 write_json(diag/'validation.json',{'valid':good,'results':results})
assert json.loads((diag/'validation.json').read_text())['valid']
print('PREREQUISITES_VERIFIED',base,flush=True)
