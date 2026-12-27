"""Recount final episode pairs and budgets from saved data. No simulator or model."""
import hashlib, json
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'runs/p9_exchange'
def load(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def domain(dom):
    sm=dom=='smac'
    d=D/dom
    summary=load(d/'outcomes.json')
    seeds=range(31101,31119) if sm else range(32101,32113)
    init={}
    steps=0;games=0;training=0
    pairs={k:[] for k in ['FF','FO','OF','OO']}
    for seed in seeds:
        for arm in pairs:
            f=d/'held'/str(seed)/(arm+'.json')
            rec=load(f)
            assert rec['name']==arm and rec['seed']==seed
            if sm:
                for e in rec['episodes']:
                    k=e['seed']
                    assert init.setdefault(k,e['initial_state_hash'])==e['initial_state_hash']
                    assert len(e['trace'])>=1 and (not e['win'] or e['trace'][-1][19]==5)
                    steps+=len(e['trace'])
                outcome=np.array([x['win'] for x in rec['episodes']],int)
                assert [x['seed'] for x in rec['episodes']]==list(range(29110000,29110080))
            else:
                npz=f.with_suffix('.npz')
                assert sha(npz)==rec['sha']
                with np.load(npz) as z:
                    x=z['states'];a=z['actions']
                h=hashlib.sha256(x[0].tobytes()).hexdigest()
                assert init.setdefault('layout_hash',h)==h
                outcome=np.any(a[:,:,0]==9,axis=0).astype(int)
                assert np.array_equal(outcome,x[-1,:,22]) and len(outcome)==2048
                steps+=18*len(outcome)
            pairs[arm].append(outcome)
            games+=len(outcome)
            if arm in ('FO','OF'):
                fn=d/str(seed)/arm
                ledger=load(fn.with_suffix('.json'))
                field,suffix=('ck','.pt') if sm else ('model','.npz')
                assert ledger[field]==sha(fn.with_suffix(suffix))==rec[field]
                budget=sum(r['steps']for r in ledger['ledger'])
                assert budget==(6144 if sm else 55296)
                training+=budget
    if sm:assert len(init)==len(set(init.values()))==80
    assert steps==sum(summary['eval_steps'].values())
    assert training==summary['new_training_steps']
    with np.load(d/'paired.npz') as z:
        for k,r in pairs.items():
            assert np.array_equal(z[k],r)
    print(dom,games,'episodes,',training,'new training steps,',steps,'evaluation steps.')
    return np.array([games,training,steps])
if __name__=='__main__':
    import sys
    ds=sys.argv[1:] or ['craft','smac']
    totals=sum(domain(d)for d in ds)
    print('Total:',*totals)
