"""Measure first-beat motion and shot release in paired-development incumbent trajectories."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[2]/'artifacts/cycle_20261122/protoss/games'
TRIALS=HERE.parent/'trials/games'
DIRECTIONS={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
RADIUS={73:.5,74:.625,4:1.}
REACH={73:.1,74:6,4:7}
def bucket(v):
    if v<.30:return 'blocked'
    if v<1.35:return 'near'
    return 'clear'
def summarize(v):
    v=sorted(v);n=len(v)
    return dict(count=n,mean=round(mean(v),3),p10=round(v[n//10],3),median=round(median(v),3),p90=round(v[n*9//10],3))
def main():
    groups=defaultdict(list); shots=defaultdict(list);speed=defaultdict(list)
    paths=[p for root,stages in ((OLD,['learn','dev']),(TRIALS,['train1','train2','train3'])) for s in stages for p in (root/s/'giant_cover_switch').glob('*/1/trace.jsonl.gz')]
    for p in paths:
        with gzip.open(p,'rt') as f: rows=[json.loads(l) for l in f]
        for k,(before,after) in enumerate(zip(rows,rows[1:])):
            prev=rows[max(0,k-1)]
            for a,u in before['allies'].items():
                z=after['allies'].get(a)
                if not z or min(u[2],z[2])<=0:continue
                i=int(a[1:]);old=prev['actions'][i];act=before['actions'][i];dx=z[1][0]-u[1][0];dy=z[1][1]-u[1][1]
                if act in DIRECTIONS:
                    vx,vy=DIRECTIONS[act];front=[]
                    for b,w in {**before['allies'],**before['visible_enemies']}.items():
                        if b==a or w[2]<=0:continue
                        x=w[1][0]-u[1][0];y=w[1][1]-u[1][1]
                        proj=x*vx+y*vy;lat=abs(x*vy-y*vx);r=RADIUS[u[0]]+RADIUS[w[0]]
                        if proj>0 and lat<r:front.append(proj-math.sqrt(max(0,r*r-lat*lat)))
                    head='steady' if k and old==act else 'turn'
                    groups[u[0],head,bucket(min(front,default=10.))].append(vx*dx+vy*dy)
                    continue
                if u[4]>8:continue
                e='e'+str(act-6); opp=before['visible_enemies']
                if act==1 and opp:
                    e=min(opp,key=lambda key: math.dist(u[1],opp[key][1])-RADIUS[opp[key][0]])
                if e not in opp:continue
                gap=math.dist(u[1],opp[e][1])-RADIUS[u[0]]-RADIUS[opp[e][0]]-REACH[u[0]]
                region='in' if gap<=.05 else ('near' if gap<=1 else 'far')
                fire=z[4]>max(0,u[4]-8)+.01
                shots[u[0],('stop' if act==1 else 'attack'),region,('post_move' if old in DIRECTIONS else 'other')].append(int(fire))
                if fire:speed[u[0]].append(z[4])
    out=dict(episodes=len(paths),movement={'/'.join(map(str,key)):summarize(v) for key,v in sorted(groups.items())},release={'/'.join(map(str,key)):summarize(v) for key,v in sorted(shots.items())},cooldown_after_firing={k:summarize(v) for k,v in speed.items()})
    (HERE/'development/native_calibration.json').write_text(json.dumps(out,indent=2))
    for key,v in out['movement'].items():
        if key.endswith('clear'):print(key,v)
    for key,v in out['release'].items():
        if '/in/' in key:print(key,v['count'],v['mean'])
if __name__=='__main__':main()
