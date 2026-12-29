#!/usr/bin/env python3
"""Run fresh, paired, single-GPU blocks without using occupied GPUs."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from prepare import ROOT,write_json
from verify import verify


def atomic(path,value):
    temp=path.with_suffix('.tmp');write_json(temp,value);temp.replace(path)


def gpu_snapshot():
    gpu=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu,clocks.current.sm,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=20).stdout
    processes=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=20).stdout
    return {'ts':time.time(),'gpu':gpu.strip(),'processes':processes.strip()}


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();base=a.base.resolve()
    lock=(base/'suite.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=json.loads((base/'offline/frozen_config.json').read_text());gpu=cfg['runtime_gpu_uuid']
    smoke=json.loads((base/'smoke/trace_validation.json').read_text());assert smoke['valid']
    state={'pid':os.getpid(),'started':time.time(),'completed':[],'active':None,'valid':False,'target_gpu_uuid':gpu}
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('live.py'),Path(__file__).with_name('run_live.sh'),Path(__file__).with_name('prepare.py'),Path(__file__).with_name('verify.py')]}
    write_json(base/'live_protocol.json',{'config':cfg,'source_sha256':sources,'fresh_processes':'2 calibration processes plus 6 formal workload/repeat processes; all 3 arms counterbalanced inside every formal process','reference':'Same full CPU IVF nprobe512 Top-5 ID set for every request; actual probes, residency, FIFO and 20 GiB checked afterwards','gpu_scope':'Only the prechecked idle GPU UUID is visible. Occupied GPU 0 is untouched.'})
    for name in ['calibration','live']:(base/name).mkdir(exist_ok=True)
    def run(name,workload,replicate=0,calibrate=False,rps=None):
        folder=base/('calibration' if calibrate else 'live')/name
        if folder.exists():raise RuntimeError(f'Inspect existing run before resuming: {folder}')
        snap=gpu_snapshot()
        foreign=[line for line in snap['processes'].splitlines() if line.startswith(gpu)]
        assert not foreign,('Target GPU occupied',foreign)
        cmd=['bash',str(ROOT/'experiments/faiss_hit_tail/run_live.sh'),'--offline',str(base/'offline'),'--output',str(folder),'--workload',workload,'--arm','all','--replicate',str(replicate)]
        if calibrate:cmd.append('--calibrate')
        if rps is not None:cmd += ['--rps',str(rps)]
        state.update(active=name,command=cmd);atomic(base/'suite_state.json',state)
        print('START',name,time.strftime('%H:%M:%S',time.gmtime()),flush=True)
        with (folder.parent/f'{name}.stdout.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state['child_pid']=proc.pid;atomic(base/'suite_state.json',state);started=time.monotonic()
            while proc.poll() is None:
                snap=gpu_snapshot();snap.update(active=name,expected_pid=proc.pid)
                with (base/'resource_samples.jsonl').open('a') as f:f.write(json.dumps(snap)+'\n')
                if time.monotonic()-started>cfg['live']['run_timeout_s']:
                    proc.terminate();proc.wait(timeout=30);raise TimeoutError(name)
                time.sleep(30)
            assert proc.returncode==0,(name,proc.returncode)
        _,validation=verify(folder,base/'offline');assert validation['valid']
        report=json.loads((folder/'report.json').read_text());state['completed'].append(name);atomic(base/'suite_state.json',state)
        print('DONE',name,'seconds',round(report['duration_s'],1),flush=True)
        return report
    try:
        rates={}
        for workload in ['deep_research','search_r1']:
            r=run(workload,workload,calibrate=True);rates[workload]=r['calibrated_rps']
            write_json(base/'calibrated_rates.json',rates);print('RPS',workload,rates[workload],flush=True)
        for rep in range(3):
            for workload in ['deep_research','search_r1'] if rep%2==0 else ['search_r1','deep_research']:
                run(f'{workload}_all_r{rep}',workload,replicate=rep,rps=rates[workload])
        state.update(valid=True,active=None,finished=time.time());atomic(base/'suite_state.json',state)
        print('SUITE_COMPLETE',flush=True)
    except Exception as exc:
        state.update(error=repr(exc),failed=time.time());atomic(base/'suite_state.json',state);raise

if __name__=='__main__':main()
