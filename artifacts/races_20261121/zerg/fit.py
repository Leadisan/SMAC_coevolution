from analyze import *
from dispatch import traits,arm_for
import sys
ARMS=sys.argv[2].split(',')
def best(data,arms):
    return max(arms,key=lambda a:sum(r['out'][a] for r in data))
def val(data,arm):return sum(r['out'][arm] for r in data)
def tree(rows,depth=0):
    b=best(rows,ARMS);inc=val(rows,b);best_split=None
    if depth>=2:return b
    thresholds={'spread':[6,15,22],'bane':[.5,1.5],'hydra':[.5,1.5,2.5,3.5],'visible':[.5,2.5],'nearest':[5,8],'ysize':[6,16]}
    for feat,points in thresholds.items():
        for cutoff in points:
            y=[r for r in rows if r['features'][feat]<=cutoff];n=[r for r in rows if r['features'][feat]>cutoff]
            if min(len(y),len(n))<max(6,len(rows)*.12):continue
            l1,l2=best(y,ARMS),best(n,ARMS);score=val(y,l1)+val(n,l2)
            if l1!=l2 and score>=inc+2:
                inc=score;best_split=(feat,cutoff,y,n)
    if not best_split:return b
    feat,c,y,n=best_split;return {'feature':feat,'at':c,'yes':tree(y,depth+1),'no':tree(n,depth+1)}
records=[]
for s in sys.argv[3:]:
    datasets=[get(s,a) for a in ARMS]
    for i in sorted(set.intersection(*[set(d) for d in datasets])):
        r=trace(s,ARMS[0],i)[0];records.append(dict(split=s,i=i,features=traits(r[1],r[2]),out={a:d[i]['outcome']=='win' for a,d in zip(ARMS,datasets)}))
assert len(records)>=20,len(records)
t=tree(records);summary={'tree':t,'n':len(records),'wins':sum(r['out'][arm_for(t,r['features'])] for r in records),'raw':{a:val(records,a) for a in ARMS},'inputs':[f"{r['split']}/{r['i']}" for r in records]}
f=HERE/(sys.argv[1]+'.json')
if f.exists():raise Exception('Already frozen')
f.write_text(json.dumps(summary,indent=2));print(summary['tree'],summary['n'],summary['wins'],summary['raw'])
