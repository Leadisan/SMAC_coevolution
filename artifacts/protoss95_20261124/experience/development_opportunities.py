"""Compare archival development candidate policies at the same native openings."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=ROOT/'artifacts/cycle_20261122/protoss/games'
def read(p):return json.loads(p.read_bytes())
def trace(p):
    with gzip.open(p.parent/'trace.jsonl.gz','rt') as f:return [json.loads(line) for line in f]
def compare(x,y):
    for f,g in zip(x,y):
        assert all(f[k]==g[k] for k in ('step','allies','visible_enemies','masks')),(f['step'],g['step'])
        if f['actions']!=g['actions']:
            actors=[a for a in f['allies'] if f['actions'][int(a[1:])]!=g['actions'][int(a[1:])]]
            assert actors
            return dict(step=f['step'],allies=len(f['allies']),visible_foes=len(f['visible_enemies']),
               changes={a:[f['allies'][a][0],f['allies'][a][2]+f['allies'][a][3],f['allies'][a][4],f['actions'][int(a[1:])],g['actions'][int(a[1:])]] for a in actors})
    assert len(x)==len(y)
    return None
def main():
    ep_rows={};arms=defaultdict(Counter)
    for split in ('dev','learn','check','fresh'):
        for base in (DATA/split/'giant_cover_switch').glob('*/*/result.json'):
            b=read(base);ep=b['episode'];x=trace(base);seed=ep['sc2_seed'];out=ep['outcome'];v=[]
            assert seed not in ep_rows
            for other in (DATA/split).glob('*/'+base.parent.parent.name+'/1/result.json'):
                if base==other:continue
                q=read(other);e=q['episode'];assert all(ep[k]==e[k] for k in ['sc2_seed','initial_state_sha256','scenario_sha256'])
                forward=compare(x,trace(other));y=e['outcome']
                assert forward or y==out
                name=q['arm'];pair='rescue' if out!='win' and y=='win' else 'cost' if out=='win' and y!='win' else 'unchanged_win_indicator'
                arms[name]['total']+=1;arms[name]['exposed_'+out]+=1;arms[name][pair]+=1;arms[name]['first_difference']+=bool(forward)
                v.append(dict(arm=name,outcome=y,difference=forward,path=str(other.relative_to(ROOT))))
            ep_rows[seed]=dict(split=split,baseline=out,alternatives=v)
    details=[(seed,row,[a for a in row['alternatives'] if a['outcome']=='win']) for seed,row in ep_rows.items() if row['baseline']=='loss']
    summary=dict(openings=len(ep_rows),contrasts=sum(len(row['alternatives']) for row in ep_rows.values()),variants=len(arms),losses=len(details),rescued_any=sum(bool(w) for _,_,w in details),
                 unchanged_in_all=sum(all(not a['difference'] for a in r['alternatives']) for _,r,_ in details),arms=dict(arms))
    (HERE/'development_pairs.json').write_text(json.dumps(ep_rows,ensure_ascii=False))
    (HERE/'development_coverage.json').write_text(json.dumps(summary,ensure_ascii=False,indent=1))
    print({k:v for k,v in summary.items() if k!='arms'})
    print(sorted(arms.items(),key=lambda kv:kv[1]['rescue']-kv[1]['cost'],reverse=True)[:5])
if __name__=='__main__':main()
