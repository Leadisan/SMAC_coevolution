"""Whole-game paired estimation for all covered natural ground-only rosters. Each native pair is auditable."""
from audit_results import compare
from summary import P,rows,gettrace,features
from collections import Counter
import json

def main(st):
    manifest=json.loads((P/'panels'/f'{st}.json').read_text())['episodes']; buckets={}; wins=Counter(); strata={}; records=[]
    for i,e in enumerate(manifest,1):
        if st=='R2' and i>64:continue
        t=e['episode_config']['team_gen']['ally_team']
        if 'medivac' in t:continue
        variant='volley_return' if st=='R5' or t.count('marauder')<3 else 'deny_return';buckets.setdefault(variant,[]).append(i)
    for arm,idxs in buckets.items():
        base='support_shot' if st=='R4' else 'champ';q=compare(st,arm,base,idxs)
        for r in q['episodes']:
            i=r['scene'];op=features(gettrace(st,base,i)[0]);group=('spread' if op['spread'] else 'compact')+('_heavy' if op['marauders']>=3 else '_mixed');stats=strata.setdefault(group,Counter());d=int(r['after']=='win')-int(r['before']=='win');
            for c in [wins,stats]:
                c['n']+=1;c['base']+=r['before']=='win';c['new']+=r['after']=='win';c['rescued']+=d>0;c['lost']+=d<0;c['changed']+=bool(r['diff'])
            records.append(r)
    z={'stage':st,'all_ground':wins,'by_opening':strata,'episodes':sorted(records,key=lambda r:r['scene'])};(P/f'{st}_ground_returns.json').write_text(json.dumps(z,indent=2));print(st,wins,strata)
if __name__=='__main__':
    import sys
    main(sys.argv[1])
