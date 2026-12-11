"""Paired contact-margin results on the preregistered 38-layout four-Stalker stratum."""
import gzip,json
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=HERE/'development/games/stratum_stalkers3'
def read(path):return json.loads((path/'result.json').read_text())['episode']
def positions(f):
    with gzip.open(f/'trace.jsonl.gz','rt') as g:return list(map(json.loads,g))
def main():
    result={}
    for arm in ['glm_contact4','learned_contact4']:
        c=Counter();changes=[]
        for i in range(1,39):
            b=ROOT/'impact_delay'/f'{i:03}'/'1';p=ROOT/arm/f'{i:03}'/'1'
            if not all((q/'result.json').is_file() for q in (b,p)):continue
            u,v=read(b),read(p);assert u['initial_state_sha256']==v['initial_state_sha256']
            c['n']+=1;c['zero_wins']+=u['outcome']=='win';c['wins']+=v['outcome']=='win'
            pos=(u['outcome']=='win',v['outcome']=='win')
            if pos==(0,1):c['saved']+=1
            if pos==(1,0):c['lost']+=1
            if pos[0]==pos[1]:continue
            ft,bt=positions(p),positions(b)
            k=next(j for j,(n,o) in enumerate(zip(ft,bt)) if n['actions']!=o['actions'])
            assert all(ft[k][q]==bt[k][q] for q in ('allies','visible_enemies','masks'))
            changes.append({'index':i,'seed':u['sc2_seed'],'step':ft[k]['step'],'zero_outcome':u['outcome'],'with_margin':v['outcome'],'zero_actions':bt[k]['actions'],'new_actions':ft[k]['actions'],'allies':ft[k]['allies'],'visible_enemies':ft[k]['visible_enemies']})
        result[arm]={'counts':dict(c),'changed_outcome_examples':changes}
    (HERE/'development/stratum_contact_results.json').write_text(json.dumps(result,indent=2));print({a:r['counts'] for a,r in result.items()})
if __name__=='__main__':main()
