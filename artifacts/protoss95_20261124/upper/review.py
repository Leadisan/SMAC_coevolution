"""Make matched whole-game labels, first-difference context and four-beat team outcomes."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
GAMES=HERE.parent/'trials/games'
BASE='giant_cover_switch'

def read(p):return json.loads(p.read_text())
def load(d):
    mark=read(d/'complete.json')
    p=d/str(mark['attempt'])
    with gzip.open(p/'trace.jsonl.gz','rt') as f:r=[json.loads(v) for v in f]
    return read(p/'result.json')['episode'],r

def total(fr):return sum(u[2]+u[3] for u in fr['allies'].values())
def account(tr,j,actors):
    h=min(j+4,len(tr)-1)
    fired={}
    for a in actors:
        shots=0
        for t in range(j,h):
            u=tr[t]['allies'].get(a);v=tr[t+1]['allies'].get(a)
            if u and v and v[4]>max(0,u[4]-8)+.45:shots+=1
        fired[a]=shots
    return dict(observable_followup=h-j,team_hp_at_horizon=round(total(tr[h]),2),resets=fired)
def diff(a,b):
    j=0
    for j,(f,g) in enumerate(zip(a,b)):
        assert all(f[k]==g[k] for k in ('allies','visible_enemies','masks','p0','actions') if k!='actions')
        if f['actions']!=g['actions']:break
    else:
        assert len(a)==len(b)
        return None
    actors={f'u{i}':[x,y] for i,(x,y) in enumerate(zip(f['actions'],g['actions'])) if x!=y}
    return dict(step=j+1,visible=len(f['visible_enemies']),live=len(f['allies']),diff=actors,
                actor={a:f['allies'][a] for a in actors}, enemies=f['visible_enemies'],alternative=g['tactic'],
                old_window=account(a,j,actors),new_window=account(b,j,actors))
def analyze(stages,arms):
    details={x:[] for x in arms};summary={}
    for stage in stages:
        for q in sorted((GAMES/stage/BASE).glob('*/complete.json')):
            d=q.parent;old,a=load(d)
            for arm in arms:
                dst=GAMES/stage/arm/d.name
                if not (dst/'complete.json').exists():continue
                new,b=load(dst)
                assert old['scenario_sha256']==new['scenario_sha256'] and old['sc2_seed']==new['sc2_seed']
                delta=diff(a,b)
                assert delta or old['outcome']==new['outcome']
                details[arm].append(dict(stage=stage,game=int(d.name),seed=old['sc2_seed'],old=old['outcome'],new=new['outcome'],first=delta))
    for arm,rs in details.items():
        summary[arm]=dict(n=len(rs),old=sum(r['old']=='win' for r in rs),new=sum(r['new']=='win' for r in rs),
                          changed=sum(r['first'] is not None for r in rs),
                          gains=sum(r['old']!='win' and r['new']=='win' for r in rs),costs=sum(r['old']=='win' and r['new']!='win' for r in rs))
    return dict(summary=summary,rows=details)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stages');parser.add_argument('arms');parser.add_argument('out')
    args=parser.parse_args()
    data=analyze(args.stages.split(','),args.arms.split(','))
    (HERE/args.out).write_text(json.dumps(data,ensure_ascii=False,indent=1))
    print(json.dumps(data['summary']))
