#!/usr/bin/env python3
"""Complete smoke acceptance, calibrated GPU blocks, analysis and plotting."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from prepare import ROOT,write_json
from verify import verify


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();base=a.base.resolve()
    state={'pid':os.getpid(),'started':time.time(),'stage':'smoke','valid':False};write_json(base/'pipeline_state.json',state)
    try:
        launch=json.loads((base/'smoke_launch.json').read_text());pid=launch['pid']
        while True:
            if (base/'smoke/failure.json').exists():raise RuntimeError((base/'smoke/failure.json').read_text())
            stat=Path(f'/proc/{pid}/stat')
            exited=not stat.exists() or stat.read_text().split(') ')[1].startswith('Z')
            if exited:break
            if time.time()-launch['started']>1200:raise TimeoutError('Smoke')
            time.sleep(15)
        _,result=verify(base/'smoke',base/'offline');assert result['valid']
        state['stage']='suite';write_json(base/'pipeline_state.json',state)
        with (base/'suite.stdout.log').open('w') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'experiments/faiss_hit_tail/suite.py'),'--base',str(base)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        state['stage']='finalize';write_json(base/'pipeline_state.json',state)
        with (base/'finalization.stdout.log').open('w') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'experiments/faiss_hit_tail/finalize.py'),'--base',str(base),'--output',str(a.output.resolve())],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(valid=True,stage='complete',finished=time.time());write_json(base/'pipeline_state.json',state)
        print('PIPELINE_COMPLETE',flush=True)
    except Exception as exc:
        state.update(stage='failed',error=repr(exc),failed=time.time());write_json(base/'pipeline_state.json',state);raise

if __name__=='__main__':main()
