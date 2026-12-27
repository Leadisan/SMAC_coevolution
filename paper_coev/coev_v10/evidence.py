"""Paired development evidence. Keep skill execution distinct from role reassignment."""
from collections import Counter
from paper_coev.coev_v9.stage1 import assert_paired
from .common import require
from .contracts import CELLS,EVENTS

def bycell(rows):
    return {c:[i for i,e in enumerate(rows) if e['planner_telemetry']['opening_cell']==c] for c in CELLS}

def pairs(x,y):
    assert_paired(x,y)
    a=x['episodes']
    b=y['episodes']
    def one(ids):
        d=[a[i]['won']-b[i]['won'] for i in ids]
        return dict(n=len(ids),net=sum(d),saved=d.count(1),lost=d.count(-1),
                actions_changed=sum(a[i]['planner_telemetry']['actions_sha256']!=
                    b[i]['planner_telemetry']['actions_sha256'] for i in ids))
    return dict(**one(range(len(a))),cells={c:one(ii) for c,ii in bycell(a).items()})

def windows(x,y,k):
    assert_paired(x,y)
    stats=Counter()
    for e,f in zip(x['episodes'],y['episodes']):
        a,b=[q['planner_telemetry']['windows'].get(k) for q in (e,f)]
        if not a and not b:
            require(e['planner_telemetry']['actions_sha256']==f['planner_telemetry']['actions_sha256'],
                    'inactive intervention changed actions')
            continue
        require(a and b and a['entry']==b['entry'],'non-identical entry to skill')
        stats['n']+=1
        stats['changed']+=int(a['actions']!=b['actions'])
        stats['saved']+=int(e['won']>f['won'])
        stats['lost']+=int(e['won']<f['won'])
        for key in ('score','lead_alive','partner_deaths','group_loss','team_hp_delta','attack_commands','stop_commands','frames'):
            stats[key]+=a[key]-b[key]
        stats['parent_score']+=b['score']
        stats['new_score']+=a['score']
        stats['positive']+=int(a['score']>b['score']+.001)
        stats['negative']+=int(a['score']<b['score']-.001)
        for key in a['raw']:stats[key]+=a['raw'][key]-b['raw'][key]
    n=stats['n']
    return dict(n=n,changed=stats['changed'],saved=stats['saved'],lost=stats['lost'],
        positive=stats['positive'],negative=stats['negative'],means={k:round(v/max(1,n),5) for k,v in stats.items()
            if k not in ('n','changed','saved','lost','positive','negative')})

def admit(w):
    m=w['means']
    if w['n']<12 or w['changed']<3:return False
    return (m['score']>=.003 and m['team_hp_delta']>=-.06) or (
        m['score']>=-.01 and (m['team_hp_delta']>=.04 or w['saved']>w['lost']))

def summary(ev):
    rows=ev['episodes']
    groups={}
    examples={}
    for c,ii in bycell(rows).items():
        t=[rows[i]['planner_telemetry'] for i in ii]
        losses=[i for i in ii if not rows[i]['won']]
        def totals(key):
            ret=Counter()
            for u in t:ret.update(u[key])
            return dict(ret)
        groups[c]=dict(n=len(ii),wins=len(ii)-len(losses),wide=sum(u['wide'] for u in t),
            giant=sum(u['giant'] for u in t),commands=totals('executed_commands'),roles=totals('guide_counts'),
            skills=totals('skill_step_counts'),event_opportunities_and_losses={k:[
              sum(k in u['opportunities'] for u in t),
              sum(k in rows[i]['planner_telemetry']['opportunities'] for i in losses)] for k in EVENTS})
        if losses:
            u=rows[losses[0]]['planner_telemetry']
            examples[c]=dict(first_loss=u['first_loss'],frames=u['trace'][:3])
    return dict(n=ev['n'],wins=ev['wins'],cells=groups,loss_examples=examples)

def alternatives(table,cells):
    return {k:sum(table[c]['event_opportunities_and_losses'][k][0] for c in cells) for k in EVENTS}

def examples(a,b,k):
    result={}
    for x,y in zip(a['episodes'],b['episodes']):
        if x['won']==y['won']:continue
        direction='saved' if x['won'] else 'lost'
        t=x['planner_telemetry']
        if direction in result:continue
        result[direction]=dict(cell=t['opening_cell'],new=t['windows'].get(k),parent=y['planner_telemetry']['windows'].get(k),
                  first_loss=t['first_loss'],parent_first_loss=y['planner_telemetry']['first_loss'])
        if len(result)==2:break
    return result
