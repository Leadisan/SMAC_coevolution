"""Audit paired SC2 continuations at the actual handoff. All development examples are drawn from local dev only."""
import json,gzip,hashlib,sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):
    result=read(path/'result.json')
    assert digest(path/'trace.gz')==result['trace'] and digest(path/'episode.SC2Replay')==result['replay']
    with gzip.open(path/'trace.gz','rt') as inp:trace=json.load(inp)
    assert len(trace)==result['steps']
    return result,trace
def event_window(tr,t,a,b,e):
    last=min(t+4,len(tr)-1)
    def weapon(q):
        c=[]
        for x,y in zip(tr[t:last],tr[t+1:last+1]):
            if q in x[1] and q in y[1]:
                c.append(y[1][q][3]>max(0,x[1][q][3]-8)+.25)
        return sum(c)
    return dict(end=last,actor_fired=weapon(a),partner_fired=weapon(b),
                actor_hp=tr[last][1].get(a,[0,0,0])[2],partner_hp=tr[last][1].get(b,[0,0,0])[2],
                target_public_hp=[v[2][e][2] if e in v[2] else None for v in tr[t:last+1]],
                team_hp=round(sum(u[2] for u in tr[last][1].values()),2))
def summarize(split):
    old_manifest=read(HERE/f'{split}.json');report=[]
    for i,ep in enumerate(old_manifest['episodes']):
        rows=[]; recs=[]
        for arm in ('current','handoff'):
            p=HERE/'games'/split/arm/f'{i:03d}';r,tr=load(p);recs.append(r);rows.append(tr)
            assert r['seed']==ep['sc2_seed'] and r['scenario']==ep['sha256']
        assert recs[0]['initial']==recs[1]['initial']
        if split=='dev':
            historical,rh=load(HERE.parent/'games/develop/refined_both'/f'{i:03d}')
            assert historical['initial']==recs[0]['initial'] and historical['outcome']==recs[0]['outcome']
            assert [r[:4] for r in rows[0]]==[r[:4] for r in rh]
        first=None
        for x,y in zip(*rows):
            assert x[:3]==y[:3]
            if x[3]!=y[3]:
                log=y[4]['handoff'];changed=[u for u in range(5) if x[3][u]!=y[3][u]]
                assert len(changed)==1 and log['applied']==['u'+str(changed[0])]
                first=dict(step=x[0],actor=log['applied'][0],entry_actor=log['source_actor'],partner=log['source_partner'],enemy=log['source_enemy'],other=log['tree_enemy'],old=x[3],new=y[3],eligibility=log)
                for k,tr in zip(('current_window','handoff_window'),rows):
                    first[k]=event_window(tr,x[0],first['actor'],first['partner'],first['enemy'])
                break
        if first is None:
            assert len(rows[0])==len(rows[1]) and recs[0]['outcome']==recs[1]['outcome']
        entries=[r for r in rows[0] if r[4].get('entry') and r[4]['entry']['changed']]
        trees=[r for r in rows[0] if r[4].get('tree') and r[4]['tree']['changed']]
        ends=[r[4]['handoff'] for r in rows[0] if r[4].get('handoff') and r[4]['handoff']['effective_entry']]
        assert len(ends)<=1
        report.append(dict(seed=ep['sc2_seed'],initial=recs[0]['initial'],scenario=ep['sha256'],old=recs[0]['outcome'],new=recs[1]['outcome'],entry_changed=bool(entries),tree_changed=bool(trees),effective_exit=bool(ends),adjacent_tree=any(z['tree_called'] for z in ends),same_actor=any(item['tree_changes'] for z in ends for item in z['public_requirements'].values()),eligible=any(z['eligible'] for z in ends),first=first))
    ct=Counter()
    for c in report:
        for k in ['entry_changed','tree_changed','effective_exit','adjacent_tree','same_actor','eligible']:ct[k]+=c[k]
        ct['changed']+=c['first'] is not None
        ct['old_win']+=c['old']=='win';ct['new_win']+=c['new']=='win'
        ct['gained']+=c['new']=='win' and c['old']!='win';ct['lost']+=c['old']=='win' and c['new']!='win'
    gr=[([sum(x['old']=='win' for x in sec),sum(x['new']=='win' for x in sec)]) for sec in (report[j:j+12] for j in range(0,len(report),12))]
    result=dict(n=len(report),totals=ct,groups=gr,cases=report)
    (HERE/f'audit_{split}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(split,len(report),dict(ct),gr)
if __name__=='__main__':summarize(sys.argv[1])
