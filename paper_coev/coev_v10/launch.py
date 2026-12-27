"""Start fresh common libraries only after all five V8 panels and process exit."""
import time
from pathlib import Path
import subprocess as sp
from .common import V8, DIR, ROOT, STARTS, read, require, run_dir, sha, exact

def v8_finished():
    ids=read(V8/'test_lock.json')['unique_labels']
    panels=('blind_300','final_confirm_150','ood_roster_150','ood_surrounded_150','blind_6v6_150')
    want=[V8/'blind'/p/(k+'.json') for k in ids for p in panels]
    missing=[str(x) for x in want if not x.is_file() or not x.stat().st_size]
    ps=sp.check_output(['ps','-eo','pid=,comm=,args='],text=True)
    active=[int(r.split()[0]) for r in ps.splitlines() if r.split()[1].startswith('python') and
        ('coev_v8.' in r or 'bicoskill_v8_1m_s2000/ledgers/' in r)]
    if missing or active:
        print(time.strftime('%T'),'waiting for V8, missing',len(missing),'active',active,flush=True)
        return False
    for path in want:
        q=read(path)
        require(len(q['episodes'])==(300 if path.parent.name=='blind_300' else 150),'incomplete V8 '+path.name)
    return True

def main():
    while not v8_finished():
        time.sleep(15)
    gpus=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    print('V8 complete, free VRAM',gpus,flush=True)
    require(len(gpus.splitlines())==4 and min(int(t.split(',')[1]) for t in gpus.splitlines())>8000,'GPU capacity')
    flag=DIR/'v8_complete.json'
    if not flag.exists():
        exact(flag,dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),v8_lock=sha(V8/'test_lock.json'),gpus=gpus,panels=5))
    jobs={}
    for i,seed in enumerate(STARTS):
        status=run_dir(seed)/'stage1.exit'
        if status.exists() and status.read_text().strip()=='0':
            continue
        jobs[seed]=sp.Popen(['bash','paper_coev/coev_v10/base.sh',str(seed),str(i*8),str(i%4)],cwd=ROOT)
        print(time.strftime('%T'),'s',seed,'gpu',i%4,'ports',i*8,i*8+7,flush=True)
        time.sleep(2)
    codes={s:p.wait() for s,p in jobs.items()}
    print('exits',codes,flush=True)
    require(not any(codes.values()),'failed base jobs')

if __name__=='__main__':main()
