"""Pair fingerprints / public prefixes, hash replay and trace, summarize whole-game changes."""
from pathlib import Path
import gzip,hashlib,json
from collections import Counter
from math import comb
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(split,arm,index):
    p=HERE/'games'/split/arm/f'{index:03d}'
    result=read(p/'result.json')
    assert result['trace']==sha(p/'trace.gz') and result['replay']==sha(p/'episode.SC2Replay')
    with gzip.open(p/'trace.gz','rt') as f:trace=json.load(f)
    assert len(trace)==result['steps']
    return result,trace,p/'result.json'
def first_fall(trace):
    return next((r[0] for r in trace if len(r[1])<5),None)
def pair(old,new):
    base,bt,_=old;candidate,ct,_=new
    assert all(base[k]==candidate[k] for k in ('seed','initial','scenario'))
    first=None;prefix=hashlib.sha256();events=[];modified=0
    for k,v in enumerate(ct):
        log=v[4]
        if isinstance(log,dict) and 'entry' in log:
            for name in ['entry','tree']:
                if log[name] is not None:
                    events.append([k,name,log[name]])
            modified+=log['base']!=v[3]
    for rb,rc in zip(bt,ct):
        assert rb[:3]==rc[:3],(base['seed'],rb[0],rc[0])
        if rb[3]!=rc[3]:
            first={'step':rb[0],'units':[i for i in range(5) if rb[3][i]!=rc[3][i]],'old':rb[3],'new':rc[3],'roles':rc[4].get('entry') or rc[4].get('tree'),'allies':rc[1],'enemies':rc[2]}
            break
        prefix.update(json.dumps(rb[:4],separators=(',',':'),sort_keys=True).encode())
    if first is None:
        assert len(bt)==len(ct) and base['outcome']==candidate['outcome']
    return dict(seed=base['seed'],old=base['outcome'],new=candidate['outcome'],first=first,
                prefix=prefix.hexdigest(),issued_skill_steps=len(events),changed_steps_on_candidate_path=modified,
                events=events,base_first_loss_step=first_fall(bt),new_first_loss_step=first_fall(ct))
def summarize(rows):
    ow=sum(x['old']=='win' for x in rows);nw=sum(x['new']=='win' for x in rows)
    recovered=sum(x['new']=='win' and x['old']!='win' for x in rows);dropped=sum(x['new']!='win' and x['old']=='win' for x in rows)
    assert recovered-dropped==nw-ow
    n=recovered+dropped
    p=1 if not n else min(1.,2*sum(comb(n,k) for k in range(min(recovered,dropped)+1))/2**n)
    return dict(games=len(rows),base_wins=ow,wins=nw,outcomes=Counter(r['new'] for r in rows),gained=recovered,lost=dropped,actual_changed=sum(r['first'] is not None for r in rows),called=sum(bool(r['events']) for r in rows),entry_called=sum(any(e[1]=='entry' for e in r['events']) for r in rows),tree_called=sum(any(e[1]=='tree' for e in r['events']) for r in rows),paired_exact_p=p)
def audit(split,arms):
    m=read(HERE/f'{split}.json');rows=[];summaries={};size=len(m['episodes'])
    for arm in arms:
        cases=[]
        for i,ep in enumerate(m['episodes']):
            old=load(split,'forecast',i)
            candidate=load(split,arm,i) if arm!='forecast' else old
            r,_,p=candidate;assert r['seed']==ep['sc2_seed'] and r['scenario']==ep['sha256']
            rows.append(dict(seed=r['seed'],arm=arm,outcome=r['outcome'],initial=r['initial'],scenario=r['scenario'],result_path=str(p.relative_to(HERE))))
            cases.append(pair(old,candidate))
        block=size//3
        summaries[arm]=dict(total=summarize(cases),thirds=[summarize(cases[start:start+block]) for start in range(0,size,block)],cases=cases)
    save(HERE/f'audit_{split}.json',summaries)
    if split=='test':save(HERE/'native_rows.json',rows)
    if split=='confirmation':save(HERE/'confirmation_rows.json',rows)
    print({arm:a['total'] for arm,a in summaries.items()})
if __name__=='__main__':
    import sys
    audit(sys.argv[1],sys.argv[2:])
