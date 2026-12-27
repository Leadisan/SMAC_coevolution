"""Recheck provenance, schedule choice, equal budget, and responses before held-out evaluation."""
from common import *
import numpy as np
def verify_stage(s,k,n):
    d=seedpath(s)
    r=load(d/(k+'.json'))
    assert sha(d/(k+'.npz'))==r['model_sha']
    assert len(r['ledger'])==n and sum(x['steps'] for x in r['ledger'])==n*10240
    assert r['chosen']==max(PLANS,key=lambda p:r['dev'][p]['events'][3])
    with np.load(d/(k+'_dev.npz')) as bank:
        for p in PLANS:
            t=bank[p+'_time']
            assert t.shape==(1024,9) and (t[:,:6]<=10).sum(0).tolist()==r['dev'][p]['events']
    return r
def check_calls(d):
    calls={}
    for k in ['r1','precommit_choice','feedback_choice']:
        a=load(d/(k+'.json'))
        acc=load(d/'calls'/k/'accepted.json')
        f=d/'calls'/k/acc['attempt']
        meta=load(f/'result.json')
        prompt=(f/'prompt.txt').read_text()
        assert acc['answer']==a==load(f/'response.json') and acc['receipt']==meta
        assert meta['effort']=='high' and meta['model_requested']=='gpt-6.3-astra'
        assert meta['status']=='complete' and meta['model_reported'] in [None,'gpt-6.3-astra']
        assert meta['response_sha256']==digest(a) and meta['prompt_sha256']==sha(f/'prompt.txt')
        assert meta['events_sha256']==sha(f/'events.jsonl')
        assert acc['signature']==digest(['gpt-6.3-astra','high',prompt,load(f/'schema.json')])
        ctx=json.loads(prompt.splitlines()[-1])
        assert ctx['start_after_two_joint_updates']==load(d/'base.json')['dev']
        if k!='r1':
            assert ctx['joint_round_spec']==load(d/'r1.json')
            assert ctx['after_four_further_joint_updates']==(None if k=='precommit_choice' else load(d/'joint.json')['dev'])
        calls[k]=meta
    assert (d/'precommit_choice.json').stat().st_mtime < (d/'joint.npz').stat().st_mtime < calls['feedback_choice']['started_unix']
    return calls
def seal():
    verify()
    hashes={}
    calls={}
    for s in SEEDS:
        d=seedpath(s)
        calls[s]=check_calls(d)
        records={k:verify_stage(s,k,n) for k,n in [('base',2),('joint',4),('uniform',8),('feedback',4),('precommit',4)]}
        for k in ['joint','feedback','precommit']:
            c=load(d/('r1.json' if k=='joint' else k+'_choice.json'))
            spec=records[k]['spec']
            assert (spec['plan'],spec['reward'])==(c['plan'],c['reward'])
            assert spec['roles']==(ROLES if k=='joint' else [c['focus']])
        assert [x['batch'] for x in records['feedback']['ledger']]==[x['batch'] for x in records['precommit']['ledger']]
        for path in d.rglob('*'):
            if path.is_file():hashes[str(path.relative_to(OUT))]=sha(path)
    lock=dict(design=sha(OUT/'design.json'),hashes=hashes,testing={p.name:sha(p) for p in [M/'verify.py',M/'testpanel.py']})
    p=OUT/'sealed.json'
    if p.exists():assert load(p)==lock
    else:save_json(p,lock)
    print('sealed',len(hashes),sha(p))
if __name__=='__main__':seal()
