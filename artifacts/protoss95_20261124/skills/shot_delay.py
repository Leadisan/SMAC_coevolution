"""Estimate relative timing of an isolated native firing event and visible opponent health changes."""
from collections import Counter
import gzip, json, math
from pathlib import Path
HERE=Path(__file__).resolve().parent
RACES=HERE.parents[2]/'artifacts/cycle_20261122/protoss/games'
NEW=HERE.parent/'trials/games'
def main():
    out=Counter();total=Counter();target=Counter()
    paths=[p for root,stages in ((RACES,['learn','dev']),(NEW,['train1','train2','train3'])) for s in stages for p in (root/s/'giant_cover_switch').glob('*/1/trace.jsonl.gz')]
    for path in paths:
        with gzip.open(path,'rt') as f:rows=list(map(json.loads,f))
        firing=[];damage=[]
        for r,z in zip(rows,rows[1:]):
            release=[a for a,u in r['allies'].items() if u[2] and a in z['allies'] and z['allies'][a][2] and z['allies'][a][4] > max(0,u[4]-8)+.01]
            losses={k for k,q in r['visible_enemies'].items() if k in z['visible_enemies'] and sum(q[2:4])-sum(z['visible_enemies'][k][2:4])>2}
            firing.append(release);damage.append(losses)
        for i in range(2,len(firing)-2):
            if len(firing[i])!=1 or any(firing[k] for k in (i-2,i-1,i+1,i+2)):continue
            a,=firing[i];r=rows[i];u=r['allies'][a];cmd=r['actions'][int(a[1:])];kind=u[0]
            total[kind]+=1
            for shift in (0,1,2):
                if damage[i+shift]:out[kind,shift]+=1
            if cmd==1:
                eligible=[(math.dist(u[1],v[1]),e) for e,v in r['visible_enemies'].items() if v[2] and e in set.union(*damage[i:i+3])]
                options=[(math.dist(u[1],v[1]),e) for e,v in r['visible_enemies'].items() if v[2]]
                if options and eligible:
                    target[kind,'sample']+=1;target[kind,'nearest']+=min(options)[1] in {e for _,e in eligible}
    result={k:{'single_shot_windows':v,'visible_damage_by_delay':[out[k,h] for h in (0,1,2)],'stop_seen':target[k,'sample'],'stop_nearest_damaged':target[k,'nearest']} for k,v in total.items()}
    (HERE/'development/isolated_release.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
