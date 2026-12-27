"""Independent post-registration readback of public development prompts and trajectories only."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,operator,sys
OUT=Path(__file__).resolve().parent
R=OUT.parents[1]/'runs/bicoskill_v12_1m_s5100'
OPS={'<':operator.lt,'<=':operator.le,'=':operator.eq,'>=':operator.ge,'>':operator.gt,'!=':operator.ne}
DOMAINS={**{x:range(6) for x in ('shooters','joint','seen','exposed','stalkers','zealots','giants')},
         **{x:range(2) for x in ('splash','weak','ready','edge','alone','last_attack','has_shot')},
         'alive':range(1,6),'type':range(3),'previous':range(4),'t':range(201),
         'contact_age':range(-1,201),'age':range(200),'attack_age':range(1,1000)}
FLOOR={'hp':(0.,1.),'minhp':(0.,1.),'danger':(0.,2.),'recent_loss':(0.,1.)}
def read(p):return json.loads(p.read_text())
def signed(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def impossible(q):
    groups=defaultdict(list)
    for c in q['when']:groups[c['x']].append(c)
    for key,terms in groups.items():
        if key in DOMAINS:values=DOMAINS[key]
        elif key in FLOOR:
            lo,hi=FLOOR[key]
            bounds=sorted({lo,hi,*[c['v'] for c in terms if lo<=c['v']<=hi]})
            values=bounds+[(a+b)/2 for a,b in zip(bounds,bounds[1:])]
        else:continue
        if not any(all(OPS[c['op']](v,c['v']) for c in terms) for v in values):return terms
    return []
def prompt(p):
    item=read(p)
    text=(p.parent/item['attempt']/'prompt.txt').read_text()
    data,end=json.JSONDecoder().raw_decode(text[text.index('{"'):])
    return data
def run(complete=True):
    if complete:assert (R/'main.exit').read_text().strip()=='0'
    summary=defaultdict(Counter)
    reads=[]
    failures=[]
    keys=set()
    inv=0
    for p in sorted((R/'calls').glob('*/accepted.json')):
        label=p.parent.name
        answer=read(p)['answer']
        for field in ('rules','p','q'):
            for i,q in enumerate(answer.get(field,[])):
                inv+=1
                problem=impossible(q)
                if problem:failures.append(dict(label=label,field=field,rule=i,tests=problem))
        if not label.startswith('survey_'):continue
        key=label[7:]
        dest=p.parent.parent/key/'accepted.json'
        if not dest.exists():
            assert not complete
            continue
        index=prompt(p)
        follow=prompt(dest)['investigation']
        assert follow['analysis']==answer
        traces=follow['requested_public_trajectories']['traces']
        items=[]
        group=('baseline' if '_forecast_' in key else 'adaptive') if key.startswith('demand_') else 'deployment'
        for r,t in zip(answer['requests'],traces,strict=True):
            assert r['source']==t['source'] and r['index']==t['index']<index['source_lengths'][r['source']]
            steps=[int(x.split()[0]) for x in t['rows']]
            assert steps==list(range(len(steps))) and len(steps)>1
            result='unfinished' if t['win'] is None else ('won' if t['win'] else 'lost')
            summary[group].update([result,t['kind']])
            which='older' if t['source'].startswith('r') and t['source'][1].isdigit() else 'latest'
            summary[group].update([which])
            summary[group]['frames']+=len(steps)
            items.append(dict(r,result=result,case=t.get('case'),kind=t['kind'],n=len(steps)-1))
        summary[group]['calls']+=1
        summary[group]['mixed']+=int({v['result'] for v in items}>={'won','lost'})
        pairs=defaultdict(list)
        for x in items:
            if x['case']:pairs[x['case']].append(x)
        for group_rows in pairs.values():
            if len({x['source'] for x in group_rows})>1:
                summary[group]['paired_same' if len({x['result'] for x in group_rows})==1 else 'paired_flip']+=1
        reads.append(dict(call=key,summary=answer,items=items))
        keys.add(key)
    counts=defaultdict(Counter)
    paths=[]
    for d in sorted((R/'seeds').glob('s*/decisions')):
        forecast=read(d/'precommit.json')
        for arm in 'ABCD':
            for i in [1,2,3]:
                ptr=d/f'{arm}_r{i}_job.json'
                if not ptr.exists():
                    assert not complete
                    continue
                x=read(ptr)
                tr=x['training']
                tag=tr['tag']
                t=tr['lib'][str(i)]['task']
                assert '_train_' in tag
                assert x['call'] in keys
                if arm in 'AB' or i==1:assert forecast[i-1]==t
                change=[k for k in ('sample','rules','reward') if t[k]!=forecast[i-1][k]]
                record=R/'jobs'/tag/'result.json'
                if not record.exists():
                    assert not complete
                    continue
                stats=read(record)['stats']
                idx=counts[arm]
                idx.update(tasks=1,edited=int(bool(change)),inactive=stats['inactive'],below500=int(stats['active']<500),
                           active=stats['active'],total=stats['steps'])
                last=str(i-1)
                if i>1:
                    idx['previous_ran']+=int(stats.get('retained_'+last,0)>0)
                    idx['after_previous']+=int(stats.get('after_'+last,0)>0)
                    idx['concurrent']+=int(stats.get('parallel_'+last,0)>0)
                deployment=d/f'{arm}_plan{i}.json'
                outcome=None
                if deployment.exists():
                    h=read(deployment)['history']
                    outcome=dict(choice=h['choice'],unit=h['unit'],from_prior=h['from_prior'],active=h['active']['active'],
                        new_allowed=any(q['skill']==str(i) for q in h['plan']),
                        old_changed=[q for q in h['plan'] if q['skill']!=str(i)]!=h['previous'])
                    idx['new_allowed']+=int(outcome['new_allowed'])
                    idx['old_changed']+=int(outcome['old_changed'])
                paths.append(dict(seed=d.parent.name,arm=arm,r=i,call=x['call'],name=t['name'],train=tag,
                        changes=change,stats=stats,decision=outcome))
    if complete:
        assert len(reads)==120 and len(paths)==96
        assert all(x['decision'] for x in paths)
    unique={p['train']:p for p in paths}
    physical=Counter(contracts=len(unique),archived_steps=sum(p['stats']['archived_steps'] for p in unique.values()),
                     archived_episodes=sum(p['stats']['archived_episodes'] for p in unique.values()),
                     truncated=sum(p['stats']['archived_truncated'] for p in unique.values()),
                     inactive=sum(p['stats']['inactive'] for p in unique.values()))
    out=dict(sealed_run=complete,summary=summary,arms=counts,unique=physical,scanned_rules=inv,unreachable=failures,
             queries=reads,records=paths)
    print(json.dumps({k:out[k] for k in ('summary','arms','unique','scanned_rules','unreachable')},ensure_ascii=False))
    if complete:(OUT/'feedback.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':run('--live' not in sys.argv)
