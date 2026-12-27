"""Recompute paired pilot-only comparisons, one row per evaluated candidate."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
from paper_coev.protocol import digest
from credit_pairs import HERE,JOBS,read,measure,collect
import json

def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def load(tag):
    assert '_dev_pilot2_128_' in tag
    d=JOBS/tag
    j=read(d/'job.json')
    assert manifest[tag]==sha(d/'ok.json')
    assert read(d/'ok.json')==dict(code=0,sha=sha(d/'result.json'),job=digest(j))
    q=read(d/'result.json')
    assert q['job_sha']==digest(j) and q['steps']['test_eval']==0
    return q
from paper_coev.coev_v14.evidence import pairs, _alignment

pending=[]; refs={}
path=HERE/'dev_manifest.json'
manifest=read(path)
assert len(manifest)==80
for tag in sorted(manifest):
    j=read(JOBS/tag/'job.json')
    assert j['panel']=='pilot2_128'
    warm=any(q['skill']=='1' for q in j['plan'])
    if '2' in j['lib']:
        pending.append((tag,j,warm))
    else:
        assert (j['seed'],warm) not in refs
        refs[j['seed'],warm]=tag

def act(a):return 'attack' if a>=6 else ('move' if a>=2 else 'stop')
out={};bonus={}
for key,tag in sorted(refs.items()):
    prior=load(tag)
    for entry,j,warm in pending:
        if (j['seed'],warm)!=key:continue
        actual=load(entry)
        net=j['lib']['2']
        parent=net['ckpt'].split('/')[-2]
        assert '_train_2_pilot_' in parent and sha(net['ckpt'])==net['sha']
        pjob=read(JOBS/parent/'job.json')
        assert j['plan']==pjob['plan'] and pjob['lib']['2']['task']==net['task']
        assert [q for q in j['plan'] if q['skill']!='2']==read(JOBS/tag/'job.json')['plan']
        assert parent not in out
        tr=net['task']
        q=pairs(actual,prior,skill='2',metric=tr['metric'])
        counts=Counter()
        for up,old in zip(actual['episodes'],prior['episodes'],strict=True):
            a,b=up['planner_telemetry']['trace'],old['planner_telemetry']['trace']
            first=next((i for i,(x,y) in enumerate(zip(a,b)) if x['commands']!=y['commands']),None)
            if first is None:
                assert up['won']==old['won']
                continue
            if _alignment(a,b,first):
                counts['unaligned']+=1
                continue
            changed=[i for i,(x,y) in enumerate(zip(a[first]['commands'],b[first]['commands'],strict=True)) if x!=y]
            if any(a[first]['roles'][i]!='2' for i in changed):
                counts['mixed_or_background']+=1
                continue
            counts['focal']+=1
            transitions=set()
            for i in changed:
                before,after=act(b[first]['commands'][i]),act(a[first]['commands'][i])
                transitions.add(before+'_'+after)
            if len(transitions)==1:
                name=next(iter(transitions))
            else:name='mixed'
            counts[name]+=1
            counts[name+'_net']+=int(up['won'])-int(old['won'])
        menu_root=JOBS.parent/'seeds'/('s'+str(j['seed']))/'decisions'
        observed=read(menu_root/'after_opening.json')['menu']
        forecast=read(menu_root/'precommit.json')['2']
        hybrid='CD' if tr in observed.values() else 'AB'
        assert (tr in forecast.values()) != (tr in observed.values())
        arm=hybrid[int(warm)]
        contributions,examples=measure(actual['episodes'],prior['episodes'],tr['reward'])
        bonus[parent]=dict(counts=contributions,arm=arm,examples=examples)
        out[parent]=dict(arm=arm,candidate=entry,reference=tag,seed=j['seed'],warm=warm,metric=tr['metric'],name=tr['name'],
                         wins=actual['wins'],reference_wins=prior['wins'],paired=q['groups']['all'],active=q['active_unit'],
                         initial_action=counts)
assert len(out)==64 and len(refs)==16
assert Counter((r['seed'],r['arm']) for r in out.values())=={
    (s,a):2 for s in range(7100,7801,100) for a in 'ABCD'}
(HERE/'dev.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
collect(bonus)
print('reference count',len(refs),'paired',len(out),'missing reference',len(pending)-len(out))

