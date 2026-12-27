"""Evaluation interventions are specified entirely by sealed training files."""
from programs import *
from isolate3 import AUX
def schedule(s):
    d=root(s)
    def read(k):return load(d/(k+'.json'))
    out={}
    def add(name,k,off=(),older=None):
        out[name]={'model':k,'disabled':sorted(off),'older_gates':older}
    add('base','base')
    for arm in ARMS:
        for t in range(1,5):
            k=key(arm,t)
            add(arm+str(t),k)
        add(arm+'_b32',arm+'_b32')
    for arm in AUX:add(arm+'4',arm+'4')
    for arm in ['full','open','stats','stats0','late','yoked']:
        k=arm+'4'
        add(arm+'_off',k,range(len(read(k)['bank'])))
    for t in range(1,5):
        k=key('full',t)
        prev=key('full',t-1)
        bank=read(k)['bank']
        before=read(prev)['bank']
        assert [v['name']for v in bank[:len(before)]]==[v['name']for v in before]
        add('block_new'+str(t),k,range(len(before),len(bank)))
        add('previous_gate'+str(t),k,older=prev)
    for i,h in enumerate(read('full4')['bank']):
        add('omit_'+str(i),'full4',[i])
    return out
