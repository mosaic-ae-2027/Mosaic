#!/usr/bin/env python3
"""Run the full accepted protocol, including validation, monitoring and plots."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from offline import ROOT,write_json
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--resume-offline',action='store_true');a=p.parse_args();base=a.base.resolve();base.mkdir(parents=True,exist_ok=True)
lock=(base/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (base/'pipeline_state.json').exists():
 old=json.loads((base/'pipeline_state.json').read_text());proc=Path(f"/proc/{old['pid']}/cmdline")
 if old['pid']!=os.getpid() and proc.exists() and 'faiss_program_aware/pipeline.py' in proc.read_text():raise RuntimeError('Another benchmark pipeline is active')
state={'pid':os.getpid(),'started':time.time(),'completed':[],'valid':False}
steps=[('prepare_run.py',['--base',str(base)])]
if a.resume_offline:
 manifest=json.loads((base/'offline/manifest.json').read_text());assert manifest['valid']
 for path,expected in manifest['hashes'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,path
else:
 steps.extend([('offline.py',['--output',str(base/'offline')]),('validate.py',['--base',str(base)]),('analyze.py',['--base',str(base)])])
steps.extend([('suite.py',['--base',str(base)]),('verify_live.py',['--base',str(base)]),('analyze.py',['--base',str(base)]),('tail_statistics.py',['--base',str(base)])])
write_json(base/'pipeline_state.json',state)
monitor_log=(base/'monitor.stdout.log').open('a')
monitor=subprocess.Popen([sys.executable,str(Path(__file__).with_name('monitor.py')),'--base',str(base)],cwd=ROOT,stdout=monitor_log,stderr=subprocess.STDOUT)
try:
 for name,args in steps:
  state['active']=name;write_json(base/'pipeline_state.json',state)
  subprocess.run([sys.executable,str(ROOT/'experiments/faiss_program_aware'/name),*args],cwd=ROOT,check=True)
  state['completed'].append(name)
 state.update(valid=True,active=None,finished=time.time());write_json(base/'pipeline_state.json',state)
except Exception as error:
 state.update(error=repr(error),failed=time.time());write_json(base/'pipeline_state.json',state);raise
finally:
 monitor_log.close()
