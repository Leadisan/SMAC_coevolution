from analyze import *
from collections import defaultdict
from statistics import median
out={};obs=list((HERE/'games/dev').glob('*/*/observer.json'))
for player in ('1','2'):
    tally=defaultdict(list)
    for p in obs:
        data=read(p);g=read(p.parent/'result.json');assert data['replay']==g['replay'];side=data['sides'][player];arm=g['arm']
        for frame,unit,neighbors,after in side['banes_lost']:
            dmg=sum(max(0,b[1]-a) for b,a in zip(neighbors,after));dead=sum(b[1]>0 and a==0 for b,a in zip(neighbors,after))
            tally[arm].append((dmg,dead,unit,frame,g['seed']))
    out[player]={}
    for arm,items in tally.items():
        v=[x[0] for x in items];out[player][arm]=dict(events=len(v),with_opposing_loss=sum(x>0 for x in v),median_nearby_hp_loss=median(v),sum_nearby_hp_loss=round(sum(v),2),multiple_opponents_died_same_loop=sum(x[1]>=2 for x in items),distinct_scenarios=len(set(x[-1] for x in items)))
p=HERE/'dev_native_bane.json';p.write_text(json.dumps(out,indent=2));print(out)
