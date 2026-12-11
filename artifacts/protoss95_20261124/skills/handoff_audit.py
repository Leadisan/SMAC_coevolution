"""Check native actor displacement and the existence of an identical prefix through the first detour."""
from pathlib import Path
from collections import Counter
import gzip,json,math
H=Path(__file__).resolve().parent
def fetch(home):
    mark=json.loads((home/'complete.json').read_text());p=home/str(mark['attempt'])
    with gzip.open(p/'trace.jsonl.gz','rt') as f:rows=list(map(json.loads,f))
    return json.loads((p/'result.json').read_text())['episode'],rows
def main():
    reports=[];stats=Counter();all_arms=['lane_first','lane_commit_once']
    for s in ('train1','train2','train3'):
        for i in range(1,25):
            root=H/'development/games'/s
            a,b=[root/arm/f'{i:03}' for arm in all_arms]
            if not all((p/'complete.json').exists() for p in (a,b)):continue
            e,ref=fetch(a);en,new=fetch(b)
            assert e['sc2_seed']==en['sc2_seed'] and e['initial_state_sha256']==en['initial_state_sha256']
            delta=next((k for k,(f,g) in enumerate(zip(ref,new)) if f['actions']!=g['actions']),None)
            row={'seed':e['sc2_seed'],'old':e['outcome'],'new':en['outcome'],'changed':delta is not None}
            if delta is not None:
                f=ref[delta];g=new[delta];assert all(f[key]==g[key] for key in ('allies','visible_enemies','masks'))
                t=g['tactic'];assert t['stage']=='return_to_requested_axis' and ref[delta-1]['tactic']['stage']=='first_detour'
                actor=t['actor'];idx=int(actor[1:]);assert g['actions'][idx]==t['requested']
                dx,dy={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}[t['requested']]
                row.update(actor=actor,step=g['step'],old_command=f['actions'][idx],new_command=t['requested'])
                if min(len(ref),len(new))>delta+1 and all(actor in w[delta+1]['allies'] for w in (ref,new)):
                    p=ref[delta+1]['allies'][actor][1];q=new[delta+1]['allies'][actor][1];adv=dx*(q[0]-p[0])+dy*(q[1]-p[1])
                    row['progress_over_original']=round(adv,3);stats['farther' if adv>.05 else 'nearer' if adv<-.05 else 'same_position']+=1
            else:assert e['outcome']==en['outcome']
            o=int(e['outcome']=='win');n=int(en['outcome']=='win')
            stats.update(dict(old=o,new=n,n=1,changed=int(delta is not None),rescued=int(n>o),cost=int(n<o)));reports.append(row)
    if len(reports)!=72:return
    (H/'development/axis_handoff.json').write_text(json.dumps({'summary':stats,'rows':reports},indent=2));print(dict(stats))
if __name__=='__main__':main()
