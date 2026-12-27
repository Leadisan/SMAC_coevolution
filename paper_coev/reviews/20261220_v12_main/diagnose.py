"""Exploratory readback after testing. No policy selection or simulation."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,json
OUT=Path(__file__).resolve().parent
R=OUT.parents[1]/'runs/bicoskill_v12_1m_s5100'
def read(path):return json.loads(path.read_text())
def main():
    assert all((R/file).read_text().strip()=='0' for file in ('main.exit','launch.exit'))
    rows=defaultdict(dict)
    for e in csv.DictReader((R/'paired.csv').open()):
        if e['panel']!='blind_512':continue
        k=e['seed'],e['case']
        assert e['arm'] not in rows[k]
        rows[k][e['arm']]=e
    assert len(rows)==4096
    test=defaultdict(Counter)
    details=defaultdict(lambda:defaultdict(Counter))
    profiles=defaultdict(Counter)
    for (s,c),g in rows.items():
        assert len(g)==11 and len({v['hash'] for v in g.values()})==1
        d=g['D']
        ids=[key for key in '123' if int(d[key])]
        cnt=profiles[s]
        cnt['multi']+=int(len(ids)>=2)
        cnt['any']+=int(len(ids)>0)
        cnt['parallel']+=int(int(d['parallel_steps'])>0)
        cnt['different_vs_base']+=int(d['actions']!=g['base']['actions'])
        cnt['all_three']+=int(len(ids)==3)
        for a,b in [('r1','base'),('r2','r1'),('D','r2'),('D','base'),('A','base'),('B','base'),('C','base'),
                    ('D','A'),('D','B'),('D','C'),('D','add_only'),('old_only','r2'),('D','drop1'),('D','drop2')]:
            name=a+'-'+b
            delta=int(g[a]['won'])-int(g[b]['won'])
            change=int(g[a]['actions']!=g[b]['actions'])
            update=dict(n=1,net=delta,saved=int(delta>0),lost=int(delta<0),diff=change)
            test[name].update(update)
            details[s][name].update(update)
            if a=='D' and b=='A':
                details[d['cell']][name].update(update)
    dev=defaultdict(Counter)
    programs={}
    for i in range(5100,5900,100):
        s=str(i)
        d=R/'seeds'/('s'+s)/'decisions'
        base=read(d/'initial.json')['diagnosis']['groups']['all']['wins']
        dev['base'].update(n=192,wins=base)
        programs[s]={}
        for a in 'ABCD':
            run=read(d/f'{a}_final.json')
            if a=='D':
                programs[s]=dict(predicted=[t['name'] for t in read(d/'precommit.json')],
                    actual=[run['lib'][k]['task']['name'] for k in '123'],
                    choice=[h['choice'] for h in run['history']])
            for k,h in enumerate(run['history'],1):
                key=str(k)
                card=h['from_prior']
                act=h['active']
                unit=h['unit']
                old=[t for t in h['plan'] if t['skill']!=key]
                used=any(t['skill']==key for t in h['plan'])
                dev[a+key].update(wins=card['wins'],saved=card['saved'],lost=card['lost'],net=card['net'],n=card['n'],
                    unit=unit['net'],unit_saved=unit['saved'],unit_lost=unit['lost'],
                    unit_active=act['active'],unit_aligned=act['aligned'],unit_changed=act['changed'],
                    unit_better=act['at8']['better'],unit_worse=act['at8']['worse'],
                    unit_measured=act['at8']['n'],old_change=int(old!=h['previous']),use=int(used))
            assert run['history'][-1]['from_prior']['wins']==base+sum(x['from_prior']['net'] for x in run['history'])
    aggregate=sum(profiles.values(),Counter())
    res=dict(test=test,byseed=details,development=dev,coverage=profiles,total_coverage=aggregate,programs=programs)
    (OUT/'diagnostics.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
    print(dict(test),aggregate)
    for k,r in sorted(dev.items()):print(k,r)
    for s in sorted(programs):print(s,programs[s])
if __name__=='__main__':main()
