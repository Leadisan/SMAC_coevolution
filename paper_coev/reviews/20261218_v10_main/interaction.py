"""Exploratory four-cell interaction. Read only after every independent test and audit passes."""
from collections import defaultdict,Counter
import csv
import json
import hashlib
from pathlib import Path
from copy import deepcopy
import numpy as np
from recheck import RUN,OUT,load,sha,MAIN,S,TASKS,signs

def analysis():
    if (RUN/'main.exit').read_text().strip()!='0' or not (OUT/'rechecked.json').exists():
        raise SystemExit('await completed independent audit')
    check=load(OUT/'rechecked.json')
    assert all(sha(RUN/k)==v for k,v in check['hashes'].items())
    index=load(RUN/'test_lock.json')['index'][MAIN]
    aliases={s:index[s]['full']==index[s]['full_parent'] for s in S}
    eq_replay={s:index[s]['full']==index[s]['replay'] for s in S}
    setups={}
    for s in S:
        plans=load(RUN/'seeds'/('s'+s)/'plans.json')
        q=plans['full']['plan']
        active=sorted(l['skill'] for l in q['layers'] if l['use']=='learned')
        assert aliases[s]==(not active)
        if len(active)!=2:continue
        first,last=active
        labels=['full_parent','without_'+last,'without_'+first,'full']
        for j,label in enumerate(labels):
            other=deepcopy(q)
            for layer in other['layers']:
                if layer['skill']==first and j not in (1,3):layer['use']='parent'
                if layer['skill']==last and j not in (2,3):layer['use']='parent'
            assert plans[label]==dict(lib=plans['full']['lib'],plan=other)
        assert len(set(index[s][k] for k in labels))==4
        setups[s]=dict(first=first,last=last,labels=labels)
    assert list(setups)==['3300']
    table=defaultdict(dict)
    with (RUN/'paired.csv').open() as f:
        for row in csv.DictReader(f):
            if row['panel']!=MAIN:continue
            key=(row['seed'],row['case'])
            table[key][row['arm']]=row
    assert len(table)==4800
    stats={}
    by_arm={}
    for s in S:
        data=[v for (seed,case),v in table.items() if seed==s]
        assert len(data)==600
        for arm in ('full','precommit'):
            v=by_arm.setdefault(arm,Counter())
            p=arm+'_parent'
            for t in data:
                a,b=t[arm],t[p]
                change=a['actions']!=b['actions']
                used=any(int(a[k]) for k in TASKS)
                assert not change or used
                outcome=int(a['won'])-int(b['won'])
                v['activated']+=int(used)
                v['changed']+=int(change)
                v['saved']+=int(outcome>0)
                v['lost']+=int(outcome<0)
                v['n']+=1
        if s not in setups:continue
        spec=setups[s]
        groups=defaultdict(list)
        for v in data:
            raw=[v[name] for name in spec['labels']]
            assert len({(e['hash'],e['sc2_seed'],e['wide'],e['giant']) for e in raw})==1
            vals=[int(e['won']) for e in raw]
            groups['all'].append(vals)
            e=raw[0]
            groups[('wide' if int(e['wide']) else 'tight')+('_giant' if int(e['giant']) else '_no_giant')].append(vals)
        for domain,rows in groups.items():
            arr=np.array(rows,dtype=int)
            a,b,c,d=arr.T
            net=d-b-c+a
            rng=np.random.default_rng(20261219)
            samples=[]
            for _ in range(50):
                samples.extend(net[rng.integers(len(net),size=(1000,len(net)))].mean(axis=1)*100)
            stats[domain]=dict(n=len(arr),wins=arr.sum(axis=0).tolist(),net_first_by_last=[int(sum(b-a)),int(sum(d-c))],
              net_last_by_first=[int(sum(c-a)),int(sum(d-b))],interaction=int(sum(net)),
              pp=round(float(net.mean()*100),4),ci95_pp=np.percentile(samples,[2.5,97.5]).round(4).tolist(),
              only_both_win=int(((d==1)&(a+b+c==0)).sum()),only_both_lose=int(((d==0)&(a+b+c==3)).sum()),
              patterns=dict(Counter(''.join(map(str,y)) for y in rows)))
    out=dict(description='Exploratory V10 interaction on paired complete games. Only one eligible training seed.',
        aliases=aliases,identical_replay=eq_replay,setup=setups,paired=by_arm,interaction=stats)
    (OUT/'interactions.json').write_text(json.dumps(out,indent=2)+'\n')
    print(by_arm,stats['all'])
if __name__=='__main__':analysis()
