"""Independent covered-withdrawal windows, including result flips and pre-deficit actions."""
from assess import HERE,game
from cover_replay import timeline
from cover_trade import measure
from experiment import native
from collections import Counter
import json,random
scope='X';arm='learned_cover';rows=[]
for r in native.read(HERE/f'reports/{scope}_{arm}.json')['cases']:
    if r['first_diff'] is None:continue
    i=r['i'];b,bt,be,bd=timeline(scope,'four_unit',i);c,ct,ce,cd=timeline(scope,arm,i);st=r['first_diff']-1;last=min(st+4,len(bt)-1,len(ct)-1)
    ids=[j for j in range(5) if bt[st]['actions'][j]!=ct[st]['actions'][j]];assert len(ids)==1;actor='u'+str(ids[0]);u=bt[st]['allies'][actor]
    f=measure(bt,st,last,actor,be);g=measure(ct,st,last,actor,ce)
    change={key:(g[key]-val) if val is not None and g[key] is not None else None for key,val in f.items()}
    rows.append(dict(scene=i,seed=b['sc2_seed'],start=st+1,actor=actor,unit_type=u[0],hp=u[2]+u[3],cd=u[4],base=b['outcome'],trained=c['outcome'],first_deficit=bd,candidate_first_deficit=cd,pre_deficit=bd is None or bd>=st+1,original=f,revised=g,change=change,window=last-st))
full=[r for r in rows if r['change']['enemy_hp'] is not None];z={}
for k in ['ally_hp','enemy_hp','actor_hp','shots','actor_shots','actor_alive','enemies','allies','net_hp']:
    x=[r['change']['ally_hp']-r['change']['enemy_hp'] if k=='net_hp' else r['change'][k] for r in full];rnd=random.Random(366);sample=sorted(sum(rnd.choices(x,k=len(x)))/len(x) for _ in range(3000));z[k]=dict(sum=round(sum(x),2),mean=sum(x)/len(x),bootstrap_mean95=[sample[75],sample[2924]])
o=dict(all_acted=len(rows),before_first_deficit=sum(r['pre_deficit'] for r in rows),winners_saved=sum(r['pre_deficit'] and r['base']!='win' and r['trained']=='win' for r in rows),winners_lost=sum(r['pre_deficit'] and r['base']=='win' and r['trained']!='win' for r in rows),four_step_full_enemy_coverage=len(full),full_coverage_window_trade=z,windows=rows,accounting='Tracker supplies enemy living count only for verifying post-hoc visibility completeness. A release is inferred from the owning unit cooldown reset. Allied/enemy team HP+shield pool prevents damage being attributed multiple times. CI resamples complete scenarios with known enemy health.')
(HERE/'reports'/'X_covered_exchange.json').write_text(json.dumps(o,indent=1)+'\n');print({k:v for k,v in o.items() if k not in ('windows','accounting','full_coverage_window_trade')});print({k:v['sum'] for k,v in z.items()})
