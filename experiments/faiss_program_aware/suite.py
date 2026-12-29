#!/usr/bin/env python3
"""Sequential, fail-closed, restartable four-GPU experiment supervisor."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from offline import ROOT, write_json, digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args()
    base=a.base.resolve();(base/'live').mkdir(exist_ok=True);(base/'calibration').mkdir(exist_ok=True)
    config=json.loads((base/'offline/frozen_config.json').read_text())
    state={'started':time.time(),'supervisor_pid':os.getpid(),'completed':[],'valid':False}
    protocol_files=['live.py','run_live.sh','suite.py']
    write_json(base/'live_protocol.json',{'config':config['live'],'sha256':{n:digest((Path(__file__).parent/n).read_text()) for n in protocol_files},
       'warmup':'last four observed common-history requests, identical across the two continuation branches',
       'run_order':'alternating workloads with a three-replicate Latin square over history/session/program',
       'reference':'CPU IVF search at nprobe=512 and top-k=5; every request must return the same ID set'})
    def run(name,workload,arm='history',replicate=0,calibrate=False,rps=None):
        folder=base/('calibration' if calibrate else 'live')/name
        report=folder/'report.json'
        if report.exists():
            value=json.loads(report.read_text());assert value['valid']
            assert value['code_sha256']==digest((Path(__file__).parent/'live.py').read_text())
            state['completed'].append(name);return value
        if folder.exists():raise RuntimeError(f'Incomplete run requires investigation before retry: {folder}')
        cmd=['bash',str(ROOT/'experiments/faiss_program_aware/run_live.sh'),'--offline',str(base/'offline'),'--output',str(folder),'--workload',workload,'--arm',arm,'--replicate',str(replicate)]
        if calibrate:cmd.append('--calibrate')
        if rps:cmd.extend(['--rps',str(rps)])
        state.update(active=name,command=cmd);write_json(base/'suite_state.json',state)
        print('START',name,time.strftime('%H:%M:%S',time.gmtime()),flush=True)
        with (folder.parent/f'{name}.stdout.log').open('w') as log:
            process=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state['child_pid']=process.pid;write_json(base/'suite_state.json',state)
            code=process.wait(timeout=3600)
        if code!=0 or not report.exists():raise RuntimeError(f'{name} failed: exit={code}')
        value=json.loads(report.read_text());assert value['valid']
        state['completed'].append(name);write_json(base/'suite_state.json',state)
        print('DONE',name,'seconds',round(value['duration_s'],1),flush=True)
        return value
    try:
        rates={}
        for workload in ['deep_research','search_r1']:
            result=run(workload,workload,calibrate=True)
            rates[workload]=result['calibrated_rps']
        write_json(base/'calibrated_rates.json',rates)
        for replicate in range(config['live']['replicates']):
            order=config['live']['arms'][replicate:]+config['live']['arms'][:replicate]
            for arm in order:
                for workload in ['deep_research','search_r1'] if replicate%2==0 else ['search_r1','deep_research']:
                    run(f'{workload}_{arm}_r{replicate}',workload,arm,replicate,rps=rates[workload])
        state.update(valid=True,active=None,finished=time.time());write_json(base/'suite_state.json',state)
        print('SUITE_COMPLETE',flush=True)
    except Exception as error:
        state.update(error=repr(error),failed=time.time());write_json(base/'suite_state.json',state);raise

if __name__=='__main__':main()
