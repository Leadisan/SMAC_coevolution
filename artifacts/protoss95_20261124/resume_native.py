"""Resume the scheduled native research panels without re-running completed openings."""
from concurrent.futures import ThreadPoolExecutor
import contextlib,fcntl,json,subprocess,sys,time,os
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[1];RUN=H/'trials/run.py';PY=ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
def script(name,args):
    with (H/(name+'.log')).open('a') as fd:
        for attempt in range(4):
            res=subprocess.run([PY,*map(str,args)],cwd=ROOT,stdout=fd,stderr=fd)
            if res.returncode==0:return
            time.sleep(8)
    raise RuntimeError(name)
def group(name,splits,arms,workers,count,freeze=None,report=None):
    script(name,[RUN,'play',splits,arms,workers,1,count]+([freeze] if freeze else []))
    if report:script(name,report)
def main():
    with (H/'resume_native.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(4) as pool:
            jobs=[
              pool.submit(group,'value/resumed','validgeometry1,validgeometry2,validgeometry3','giant_cover_switch,forward_model,shot_history_safe,geometry_blend,clock_geometry,clock_geometry_low',5,32,'geometry_screen_1'),
              pool.submit(group,'upper/r004/resumed','stratum_stalkers3','release_p0_k0,release_p0_k1,release_p1_k0,release_p1_k1',3,38,None,[H/'upper/r004/audit.py']),
              pool.submit(group,'outcome/resumed','train1,train2,train3','return_gate_v2,return_end_v2,return_open_v2',3,24,None,[H/'upper/review.py','train1,train2,train3','return_gate_v2,return_end_v2,return_open_v2','../outcome/results.json']),
              pool.submit(group,'reservations/resumed','train1,train2,train3','ledger_explicit_v2,ledger_auto_v2,ledger_team_v2',2,24,None,[H/'upper/review.py','train1,train2,train3','ledger_explicit_v2,ledger_auto_v2,ledger_team_v2','../reservations/results.json']),
              pool.submit(script,'evolution/resumed',[H/'evolution/population.py'])]
            for j in jobs:j.result()
if __name__=='__main__':main()
