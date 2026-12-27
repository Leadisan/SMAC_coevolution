"""Prefetch the last teams' independent precommitments while the first six are serial within team."""
import upper2 as u
import shutil
from controls import *
def stage(s):return OUT/'prefetch'/str(s)
u.root=stage
def start(s):
    d=stage(s)
    d.mkdir(exist_ok=True,parents=True)
    shutil.copy2(root(s)/'base.json',d/'base.json')
    for i in range(1,5):
        k='open'+str(i)
        calls=root(s)/'calls'/k
        if calls.exists():return
        u.ask(s,'open',i)
        if calls.exists():return
        calls.parent.mkdir(parents=True,exist_ok=True)
        (d/'calls'/k).rename(calls)
        (root(s)/'plans').mkdir(exist_ok=True)
        (d/'plans'/(k+'.json')).rename(root(s)/'plans'/(k+'.json'))
        shutil.copy2(root(s)/'plans'/(k+'.json'),d/'plans'/(k+'.json'))
if __name__=='__main__':
    with u.concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(start,SEEDS[-5:]))
