"""Trace audit of finished arm D development jobs. No fitting or blind data access."""
from collections import Counter
import json
from pathlib import Path
import sys

from audit import four_window
from paper_coev.coev_v13.common import DIR, STARTS, read, sha, digest
from paper_coev.coev_v13.routing import MODES
from paper_coev.coev_v13.evidence import _alignment
from paper_coev.protocol import assert_paired


def fetch(tag, panel, hashes):
    assert '_dev_' in tag
    d = DIR/'jobs'/tag
    job = read(d/'job.json')
    assert job['kind']=='dev' and job['panel']==panel
    hashes[tag] = sha(d/'result.json')
    assert read(d/'ok.json') == dict(code=0,sha=hashes[tag],job=digest(job))
    data = read(d/'result.json')
    assert data['job_sha']==digest(job)
    return data


def tel(e):
    return e['planner_telemetry']


def paired(ref, rec):
    assert_paired(ref, rec)
    return zip(ref['episodes'],rec['episodes'],strict=True)


def compare(ref, rec):
    c=Counter()
    for a,b in paired(ref,rec):
        c.update(n=1,wins_ref=a['won'],wins=b['won'],saved=b['won']>a['won'],
                 lost=b['won']<a['won'],changed=tel(a)['actions_sha256']!=tel(b)['actions_sha256'])
    return c


def assignment(a,b,k,c):
    """Compare two alternative assignments only before state divergence."""
    t=tel(a)['entries'].get(k)
    u=tel(b)['entries'].get(k)
    if t is None:
        assert u is None
        return
    x,y=tel(a)['trace'],tel(b)['trace']
    assert _alignment(x,y,t) is None
    c.update(eligible=1,not_used=u is None,later=u is not None and u>t)
    q,r=x[t],y[t]
    ids=[i for i,m in enumerate(q['roles']) if m==k]
    new=[i for i,m in enumerate(r['roles']) if m==k]
    same=ids==new
    assert ids
    different_goal=same and any(q['meta']['targets'][i]!=r['meta']['targets'][i] for i in ids)
    c.update(entry_members_changed=not same and u==t,
             entry_goal_changed=different_goal,entry_command_changed=q['commands']!=r['commands'],
             entry_new_enemy=any(q['commands'][i]>=6 and r['commands'][i]>=6 and
                                 q['commands'][i]!=r['commands'][i] for i in ids))


def phase(s,k):
    d=DIR/'seeds'/f's{s}'/'decisions'
    job=read(d/f'D_r{k}_job.json')
    plan=read(d/f'D_plan{k}.json')
    hashes={}
    estimate=job['estimates']
    fit={m:fetch(job['fit'][m],f'learn{k}_256',hashes) for m in MODES}
    result=dict(sha=hashes,fit={},selected=plan['history']['choice'],
                nominated=plan['history']['selection']['choice'],tree=estimate['tree'],
                best=estimate['best']['mode'])
    ref=fit['direct']
    for m,x in fit.items():
        c=result['fit'][m]=compare(ref,x)
        assert c['wins']==estimate['evidence']['fixed_wins'][m]
        for a,b in paired(ref,x):
            assignment(a,b,k,c)
    assert result['fit']['direct']['eligible']==estimate['evidence']['eligible']
    outcomes=list(zip(*([int(e['won']) for e in fit[m]['episodes']] for m in MODES),strict=True))
    result['discordant']=sum(max(y)>min(y) for y in outcomes)
    result['hindsight_above_fixed']=sum(max(y) for y in outcomes)-max(x['wins'] for x in result['fit'].values())
    del fit,ref,x
    load=lambda name: fetch(plan['sources'][name],'explore_192',hashes)
    result['tree_vs_constant']=compare(load('constant'),load('tree'))
    result['both_vs_add']=compare(load('add'),load('both'))
    result['nominated_vs_old']=compare(*(fetch(plan['sources']['confirm_'+n],f'confirm{k}_192',hashes)
                                         for n in ('ref','choice')))
    assert plan['finaltag']==plan['sources'].get(result['selected'],plan['finaltag'])
    incumbent=load('old')
    final=fetch(plan['finaltag'],'explore_192',hashes)
    result['final_vs_old']=compare(incumbent,final)
    for name,t in [('old',incumbent),('chosen',final)]:
        c=result['window_'+name]=Counter()
        for e in t['episodes']:
            tr=tel(e)['trace'][:-1]
            # Only count the round in question as a new participant.
            four_window(c,[dict(f,roles=[x if x==k else 'base' for x in f['roles']]) for f in tr],False)
            c['active_anywhere']+=k in tel(e)['entries']
        del c['duo']
    return result


if __name__=='__main__':
    k=sys.argv[1]
    assert k in ('2','3')
    rows={s:phase(s,k) for s in STARTS}
    path=Path(__file__).resolve().with_name(f'decisions{k}.json')
    path.write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
    for m in MODES:
        print(m,dict(sum((row['fit'][m] for row in rows.values()),Counter())))
    for m in ('tree_vs_constant','both_vs_add','nominated_vs_old','final_vs_old','window_chosen','window_old'):
        print(m,dict(sum((row[m] for row in rows.values()),Counter())))
    for m in ('discordant','hindsight_above_fixed'):
        print(m,sum(row[m] for row in rows.values()))
