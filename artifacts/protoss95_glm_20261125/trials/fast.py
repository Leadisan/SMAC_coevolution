"""Fast paired summary from result files only (no trace parsing), with opening features taken from the
manifest's public parameters.  Usage: fast.py <panel> <base arm> <arm,arm..> [groups]
groups: all | reach (enemies able to hit our units at the spawn) | roster | both"""
import sys,json,math,collections
from pathlib import Path
HERE=Path(__file__).resolve().parent
RT={'zealot':(.1,.5),'stalker':(6.,.625),'colossus':(7.,1.)}
def outcomes(split,arm):
    out={}
    for d in (HERE/'games'/split/arm).glob('*'):
        c=d/'complete.json'
        if not c.is_file():continue
        try:res=json.loads((d/str(json.loads(c.read_text())['attempt'])/'result.json').read_text())
        except Exception:continue
        ep=res['episode'];prof={k:v.get('count_per_side',0) for k,v in res.get('balance_audit',{}).get('profiles',{}).items()}
        out[int(d.name)]=dict(win=ep['outcome']=='win',da=ep['info'].get('dead_allies'),de=ep['info'].get('dead_enemies'),steps=ep['steps'],
            S=prof.get('Stalker',0),Z=prof.get('Zealot',0),C=prof.get('Colossus',0))
    return out
def features(split):
    m=json.loads((HERE/'manifests'/(split+'.json')).read_text());f={}
    for n,e in enumerate(m['episodes'],1):
        c=e['episode_config'];ally=c['team_gen']['ally_team'];foe=c['team_gen']['enemy_team']
        ap=c['ally_start_positions']['item'];ep=c['enemy_start_positions']['item']
        hit=sum(1 for a,pa in zip(ally,ap) if any(math.dist(pa,pe)<=RT[t][0]+RT[t][1]+RT[a][1] for t,pe in zip(foe,ep)))
        near=min(math.dist(pa,pe) for pa in ap for pe in ep)
        f[n]=dict(hit=hit,near=near,roster='S%dZ%dC%d'%(ally.count('stalker'),ally.count('zealot'),ally.count('colossus')))
    return f
def sign(r,l):
    n=r+l
    if n==0:return 1.
    k=min(r,l);return min(1.,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
def group(g,feat,mode):
    if mode=='all':return 'all'
    h=min(feat['hit'],2)
    if mode=='reach':return f'{h} unit(s) in enemy reach at spawn'
    if mode=='roster':return feat['roster']
    return (f'{h} in reach',feat['roster'])
def main(split,base,arms,modes):
    F=features(split);B=outcomes(split,base)
    for arm in arms:
        C=outcomes(split,arm)
        for mode in modes:
            tab=collections.defaultdict(lambda:[0,0,0,0,0])
            for i,c in C.items():
                b=B.get(i)
                if b is None or i not in F:continue
                t=tab[group(i,F[i],mode)]
                t[0]+=1;t[1]+=b['win'];t[2]+=c['win'];t[3]+=(not b['win']) and c['win'];t[4]+=b['win'] and not c['win']
            print(arm,'|',mode)
            for k in sorted(tab,key=lambda k:(k!='all',-tab[k][0])):
                n,bw,cw,r,l=tab[k]
                if n<150:continue
                print(f'   {k:34s} n={n:4d} base {100*bw/n:5.1f}% cand {100*cw/n:5.1f}%  rescued {r:3d} lost {l:3d} net {r-l:+4d} ({100*(r-l)/n:+.1f}% ± {100*math.sqrt(r+l)/n:.1f}) p={sign(r,l):.3f}',flush=True)
if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],sys.argv[3].split(','),sys.argv[4].split(',') if len(sys.argv)>4 else ['all'])
