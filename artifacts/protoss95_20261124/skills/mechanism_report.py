"""Audit paired changed commands under the shared 38 development layouts."""
import json,gzip,sys
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent
def native(folder):
    mark=json.loads((folder/'complete.json').read_text());sub=folder/str(mark['attempt'])
    with gzip.open(sub/'trace.jsonl.gz','rt') as stream:tr=list(map(json.loads,stream))
    return json.loads((sub/'result.json').read_text())['episode'],tr
def main(names):
    root=H/'development/games/stratum_stalkers3';report={}
    for name in names:
        sets={};counts=Counter();rows=[]
        for q in sorted((root/name).glob('*/complete.json')):
            old,b=native(root/'glm_contact4'/q.parent.name);new,n=native(q.parent)
            assert old['sc2_seed']==new['sc2_seed'] and old['initial_state_sha256']==new['initial_state_sha256']
            d=None
            for i,(f,g) in enumerate(zip(b,n)):
                assert all(f[k]==g[k] for k in ('allies','visible_enemies','masks'))
                if f['actions']!=g['actions']:
                    diff=[(a,c,g['actions'][a]) for a,c in enumerate(f['actions']) if g['actions'][a]!=c]
                    d=dict(step=f['step'],actors=diff,old=f['tactic'],candidate=g['tactic'],
                           live=len(f['allies']),visible=len(f['visible_enemies']),public_allies=f['allies'],public_enemies=f['visible_enemies']);break
            if not d:assert old['outcome']==new['outcome']
            o=old['outcome']=='win';w=new['outcome']=='win'
            counts.update(dict(n=1,old=int(o),wins=int(w),rescued=int(w and not o),cost=int(o and not w),changed=int(bool(d))))
            if d and o!=w:rows.append(dict(seed=old['sc2_seed'],index=int(q.parent.name),baseline=old['outcome'],new=new['outcome'],window=d))
        if counts['n']==38:report[name]={'summary':dict(counts),'changed_outcome':rows}
    if report:
        path=H/'development/skill_mechanisms.json';existing=json.loads(path.read_text()) if path.exists() else {}
        existing.update(report);path.write_text(json.dumps(existing,indent=2))
        print({n:r['summary'] for n,r in report.items()})
if __name__=='__main__':main(sys.argv[1:])
