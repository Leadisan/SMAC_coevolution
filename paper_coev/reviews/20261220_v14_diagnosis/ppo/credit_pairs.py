"""Immediate command-aligned attack bonus against the paired unchanged development policy."""
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
JOBS=Path('paper_coev/runs/bicoskill_v14_1m_s7100/jobs')
def read(f):return json.loads(f.read_text())
def measure(a,b,w):
    """Candidate a vs control b. Restrict to exactly one unit diverging, movement -> attack."""
    c=Counter()
    examples=[]
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        assert all(u[x]==v[x] for x in ('case_id','seed','initial_state_hash','strict_restart'))
        x=u['planner_telemetry']['trace']; y=v['planner_telemetry']['trace']
        d=next((t for t,(f,g) in enumerate(zip(x,y)) if f['commands']!=g['commands']),None)
        if d is None:continue
        f,g=x[d],y[d]
        assert all(p['prefix']==q['prefix'] and p['obs']==q['obs'] for p,q in zip(x[:d+1],y[:d+1],strict=True))
        ids=[j for j in range(5) if f['commands'][j]!=g['commands'][j]]
        if len(ids)!=1:continue
        j=ids[0];cmd=f['commands'][j];old=g['commands'][j];enemy=cmd-6
        if not (cmd>=6 and 2<=old<=5):continue
        assert f['roles'][j]=='2' and f['legal'][j] & (1<<enemy)
        c['move_to_attack']+=1
        c['net']+=u['won']-v['won']
        if f['enemy'][enemy]<0 or g['enemy'][enemy]<0:
            c['legal_not_visible']+=1
            continue
        if d>0 and x[d-1]['commands'][j]>=6:
            c['recent_attack_command']+=1
            c['recent_net']+=u['won']-v['won']
        if x[d+1]['enemy'][enemy]<0 or y[d+1]['enemy'][enemy]<0 or not all('route_inputs' in z[d+1] for z in (x,y)):
            c['censored']+=1
            continue
        def hp(z,t):return z[t]['route_inputs']['enemy_hp'][enemy]
        assert hp(x,d)==hp(y,d)
        loss=min(1.,max(0.,hp(x,d)-hp(x,d+1)))
        ref=min(1.,max(0.,hp(y,d)-hp(y,d+1)))
        c['both_visible']+=1
        c['new_positive_drop']+=int(loss>0.)
        c['other_attacker']+=int(f['commands'].count(cmd)>1)
        delta=loss-ref
        key='higher' if delta>1e-6 else ('lower' if delta<-1e-6 else 'same')
        c['immediate_'+key]+=1
        goal=f['meta']['targets'][j]
        bonus=2.*loss*(w['trade']+w['focus']*(goal==enemy))/(8.*f['commands'].count(cmd))
        if bonus>0:
            c['positive_component']+=1
            c['positive_component_'+key]+=1
            c['bonus_sum']+=bonus
            if f['commands'].count(cmd)>1:c['bonus_with_peers']+=1
            if delta<=1e-6:
                c['no_gain_bonus_sum']+=bonus
                c['no_gain_net']+=u['won']-v['won']
                if d+4<min(len(x),len(y)) and all('route_inputs' in z[t] and z[t]['enemy'][enemy]>=0
                      for t in range(d+1,d+5) for z in (x,y)):
                    c['observable4']+=1
                    diff4=hp(y,d+4)-hp(x,d+4)
                    c['gain4' if diff4>1e-6 else 'loss4' if diff4<-1e-6 else 'equal4']+=1
                if len(examples)<3:
                    examples.append(dict(case=i,step=d,actor=j,enemy=enemy,commands=f['commands'],control=g['commands'],
                         previous=x[d-1]['commands'] if d else [],drop=loss,control_drop=ref,bonus=bonus,
                         win=u['won'],control_win=v['won']))
    return dict(c),examples


def collect(out):
    totals={k:Counter() for k in ['all','A','B','C','D']}
    for record in out.values():
        totals['all'].update(record['counts'])
        totals[record['arm']].update(record['counts'])
    (HERE/'credit_pairs.json').write_text(json.dumps(dict(by_job=out,totals=totals),indent=2,sort_keys=True)+'\n')
    print(totals['all'], totals['D'])
