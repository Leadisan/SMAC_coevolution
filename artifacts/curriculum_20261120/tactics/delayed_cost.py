"""Exchange accounting over the four decisions after each first divergent team order."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from audit import HERE, BASE, ROOT, read, write, run, checked, local
from behavior import fired, ordered


def measure(split,arm,i,episode,rows,j):
    deaths=local.tracker.deaths(split,arm,i)
    end=min(j+4,len(rows)-1)
    # Terminal outcomes remain scored separately when a fourth subsequent observation is unavailable.
    if end<j+4:
        return None
    own_start=sum(u[2]+u[3] for u in rows[j]['allies'].values())
    own_end=sum(u[2]+u[3] for u in rows[end]['allies'].values())
    shots=sum(fired(rows[k],rows[k+1],b) for k in range(j,end) for b in rows[k]['allies'])
    native=[d for d in deaths if rows[j]['step']<=d['step']<rows[end]['step']]
    return dict(own_hp_shield_spent=own_start-own_end,own_cooldown_resets=shots,
                allied_deaths=sum(d['side']=='friendly' for d in native),enemy_deaths=sum(d['side']=='enemy' for d in native))


def main(split,arm,n):
    suffix='_observed' if 'bait' in arm else ''
    pairs=read(HERE/'reports'/f'{split}_{n}_{arm}{suffix}.pairs.json')
    groups={'all':[],'quiet':[],'chased':[],'full':[]}
    for r in pairs:
        if r['divergence'] is None:continue
        i=r['scene'];sc=read(run.manifest(split))['episodes'][i-1];j=r['divergence']-1
        a,ra=checked(split,BASE,i,sc);b,rb=checked(split,arm,i,sc)
        old,new=measure(split,BASE,i,a,ra,j),measure(split,arm,i,b,rb,j)
        if old is None or new is None:continue
        assert ra[j]['before']==rb[j]['before']
        row=dict(seed=sc['sc2_seed'],step=j+1,base=old,candidate=new)
        groups['all'].append(row)
        chase=bool(r['new']['mechanism'].get('enemy_order_and_both_converged'))
        groups['chased' if chase else 'quiet'].append(row)
        if r['new']['mechanism'].get('pursuit_then_two_cover_fire'):groups['full'].append(row)
    output={}
    for name,rows in groups.items():
        totals={k:round(sum(q['candidate'][k]-q['base'][k] for q in rows),3) for k in
                ('own_hp_shield_spent','own_cooldown_resets','allied_deaths','enemy_deaths')}
        output[name]=dict(n=len(rows),sum_paired_differences=totals)
    write(HERE/'reports'/f'{split}_{n}_{arm}_costs.json',dict(groups=output,records=groups['all']))
    print(arm,output['all'])


if __name__=='__main__':
    split,arms,n=sys.argv[1:]
    for a in arms.split(','):main(split,a,int(n))
