"""Use development only to find skills that cover different failures and losses."""
from pathlib import Path
from collections import Counter
import json
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def outcomes(root):
    result={}
    for s in ['train1','train2','train3']:
        for arm in (root/s).glob('*'):
            into=result.setdefault(arm.name,{})
            for p in arm.glob('*/complete.json'):
                q=p.parent/str(read(p)['attempt'])/'result.json';e=read(q)['episode']
                into[(s,int(p.parent.name))]=(e['sc2_seed'],e['initial_state_sha256'],e['outcome']=='win')
    return result
if __name__=='__main__':
    all_arms={}
    for root in (HERE/'games',HERE.parent/'skills/development/games'):
        for a,data in outcomes(root).items():
            if a in all_arms:
                for k,v in data.items():
                    if k in all_arms[a]:assert v==all_arms[a][k]
                all_arms[a].update(data)
            else:all_arms[a]=data
    base=all_arms['giant_cover_switch'];rows=sorted(base);good={}
    for a,d in all_arms.items():
        if set(d)!=set(base):continue
        assert all(base[r][:2]==d[r][:2] for r in rows)
        good[a]={r for r in rows if d[r][2]}
    incumbent=good['giant_cover_switch'];menu=['giant_cover_switch','forward_model','shot_history_safe','screen_orbit']
    used=set.union(*(good[a] for a in menu));tail=set(rows)-used
    info={}
    for a,won in good.items():
        info[a]=dict(wins=len(won),recovered=len(won-incumbent),regressed=len(incumbent-won),novel=sorted(tail&won))
    best=sorted(info,key=lambda a:(len(info[a]['novel']),info[a]['wins'],a),reverse=True)
    out=dict(n=len(rows),initial=menu,oracle=len(used),all_oracle=len(set.union(*good.values())),arms=len(good),novel_arms={a:info[a] for a in best})
    (HERE/'reports/development_portfolio.json').write_text(json.dumps(out,indent=1))
    print(len(used),len(set.union(*good.values())),len(good))
    for a in best[:18]: print(a,info[a]['wins'],info[a]['recovered'],info[a]['regressed'],info[a]['novel'])
