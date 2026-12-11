"""Validate a new seeded CreateGame inside a reused SC2 process on development trials only."""
from study import *
from contextlib import contextmanager
sys.path.insert(0,str(native.ADAPTER))
from pysc2.run_configs.platforms import Linux
from bridge.environment import ReplayableEnv
@contextmanager
def reuse_process():
    old_start=Linux.start;old_close=ReplayableEnv.close;process=[]
    def launch(obj,*args,**kwargs):
        if not process:process.append(old_start(obj,*args,**kwargs))
        return process[0]
    def leave(wrapper):
        wrapper.env._sc2_proc=None
    Linux.start=launch;ReplayableEnv.close=leave
    try:yield
    finally:
        Linux.start=old_start;ReplayableEnv.close=old_close
        if process:process[0].close()
@contextmanager
def one_slot():
    with (HERE/'tmp'/'admission').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX);slot=None
        while slot is None:
            for j in range(12):
                f=(HERE/'tmp'/'slots'/str(j)).open('a')
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:f.close();continue
                slot=f;break
            if slot is None:time.sleep(.05)
    with slot:yield
def pair(s,arm,i,folder):
    start=time.monotonic();native.one(s,arm,i,folder)
    result=native.read(folder/'result.json');oe,ot=fetch(s,arm,i,True);ne=result['episode']
    assert len(ot)==ne['steps'] and oe['initial_state_sha256']==ne['initial_state_sha256'] and oe['outcome']==ne['outcome']
    with gzip.open(folder/'trace.jsonl.gz','rt') as f:
        for j,(x,line) in enumerate(zip(ot,f)):
            y=json.loads(line)
            assert x==y,(s,arm,i,j,[k for k in x if x[k]!=y[k]])
    return dict(s=s,arm=arm,i=i,outcome=oe['outcome'],steps=len(ot),seconds=round(time.monotonic()-start,3),full_trace_equal=True,replay_hash=native.sha(folder/'episode.SC2Replay'))
if __name__=='__main__':
    base=HERE/'warm_check';base.mkdir(exist_ok=True);stats=[]
    with one_slot(),reuse_process():
        for k,i in enumerate([10,30,10,18]):
            out=base/f'{k:02d}';out.mkdir();stats.append(pair('learn','pair_release',i,out))
    native.write(HERE/'reports'/'warm_development_parity.json',dict(method='Fresh SC2 CreateGame for every map seed and equality of every serialized trace field, including memory fingerprint and submitted commands.',games=stats));print(stats)
