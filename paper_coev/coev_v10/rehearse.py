"""Short native R2 check using non-study actors. Training only."""
import sys
import torch
from .preflight import TASK,MODEL
from .common import DIR,read,exact,require
from .contracts import EMPTY,overlay
from .train import train

def main(i):
    torch.set_num_threads(1)
    dev=torch.device('cuda:'+str(i*3))
    torch.cuda.set_device(dev)
    second=dict(TASK,name='after contact',event='midfight',partners='all')
    lib={'r2':dict(task=second)}
    plan=EMPTY
    if i:
        lib['r1']=dict(task=TASK,**read(DIR/'preflight/ppo1_0/trained.json')['snapshots']['late'])
        plan=overlay(plan,'r1',TASK)
    job=dict(base=MODEL,lib=lib,kind='train',plan=overlay(plan,'r2',second),round=2,seed=3900,tag='rehearsal')
    d=DIR/'preflight'/f'rehearse_{i}'
    d.mkdir(exist_ok=True,parents=True)
    r=train(d,job,128+8*i,dev,preflight_steps=3072)
    require((r['stats'].get('retained_r1',0)>0)==bool(i),'new skill bypassed')
    exact(d/'trained.json',r)

if __name__=='__main__':main(int(sys.argv[1]))
