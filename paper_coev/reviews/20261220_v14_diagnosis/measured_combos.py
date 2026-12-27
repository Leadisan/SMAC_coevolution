"""Reuse developer panel cells with both candidate and older skills experimentally switched."""
from pathlib import Path
from collections import Counter
import json,hashlib
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def one(version):
    run=HERE.parents[1]/'runs'/('bicoskill_v13_1m_s6100' if version==13 else 'bicoskill_v14_1m_s7100')
    rows=[]
    for f in sorted((run/'seeds').glob('s*/decisions/D_plan[23].json')):
        v=read(f)
        h=v['history']
        ev=v['feedback']['prior_evidence']
        job={}
        def task(m):
            tag=v['sources'][m]
            assert '_dev_explore_192_' in tag
            return read(run/'jobs'/tag/'job.json')
        solo=task('solo')
        new=task(h['gate'])
        old=task('old')
        both=task('both')
        add=task('add')
        edit=task('edit')
        assert new['lib'][h['skill']]==solo['lib'][h['skill']]
        assert new['plan']==solo['plan']+old['plan']
        assert not task('base')['plan']
        assert both['plan']==add['plan'][:len(h['replan']['insert'])]+edit['plan']
        assert add['plan'][len(h['replan']['insert']):]==old['plan']
        assert all(q['panel_hash']==old['panel_hash'] and q['base']==old['base'] for q in [new,solo,edit,add,both,task('base')])
        m={k:d['all'] for k,d in ev['deployment_differences'].items()}
        w={k:d['all'] for k,d in v['feedback']['tests'].items()}
        assert m['solo']['wins']-m['base']['wins']==m['solo_vs_base']['net']
        for q in ['add','both','edit']:
            assert w[q]['wins']-m['old']['wins']==w[q]['net']
        assert m['new']['wins']-m['old']['wins']==m['new']['net']
        rows.append(dict(seed=f.parents[1].name,r=int(h['skill']),prior=sorted({z['skill'] for z in old['plan']}),
             f=str(f.relative_to(run)),sha=hashlib.sha256(f.read_bytes()).hexdigest(),
             raw=dict(n=m['old']['n'],base=m['base']['wins'],solo=m['solo']['wins'],old=m['old']['wins'],new=m['new']['wins'],
               solo_gain=m['solo_vs_base']['net'],as_member=m['new']['net'],older_interaction=m['new']['net']-m['solo_vs_base']['net'],
               add=w['add']['net'],edit=w['edit']['net'],both=w['both']['net'],edit_interaction=w['both']['net']-w['edit']['net']-w['add']['net'],
               confirmation=h['confirm']['net'])))
    result={'rows':rows,'totals':{}}
    for k in (2,3):
        c=Counter()
        for row in rows:
            if row['r']==k:c.update(row['raw'])
        result['totals'][str(k)]=dict(c)
    return result
if __name__=='__main__':
    data={str(v):one(v) for v in (13,14)}
    for v,val in data.items():print(v,val['totals'])
    (HERE/'measured_combos.json').write_text(json.dumps(data,indent=2))
