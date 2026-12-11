"""Paired screening summary. Usage: screen.py <panel,panel..> <base arm> <cand arm> [subgroup]
Subgroups: all | early (first contact by beat 1, from the base game) | late | s3 (>=3 Stalkers) | s2 (<=2)"""
import sys,math,collections
import lib
RANGE={73:.1,74:6.,4:7.};RAD={73:.5,74:.625,4:1.}
def first(g):
    for b,(now,nxt) in enumerate(zip(g['rows'],g['rows'][1:])):
        foes=now['visible_enemies']
        if foes and any(RANGE[u[0]]+RAD[u[0]]+RAD[v[0]]+.375>=math.dist(u[1],v[1]) for u in now['allies'].values() for v in foes.values()): return b
    return 99
def sign(r,l):
    n=r+l
    if n==0: return 1.
    k=min(r,l);return min(1.,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
def pick(g,sub):
    if sub=='all': return True
    if sub=='early': return g['roster']['dispersed'] and first(g)<=1
    if sub=='late': return g['roster']['dispersed'] and first(g)>=2
    if sub=='s3': return g['roster']['stalkers']>=3
    if sub=='s2': return g['roster']['stalkers']<=2
    if sub=='clustered': return not g['roster']['dispersed']
    raise ValueError(sub)
def main(panels,base,arms,subs=('all',)):
    B=[g for s in panels.split(',') for g in lib.panel(s,base)]
    for arm in arms:
        C=[g for s in panels.split(',') for g in lib.panel(s,arm)]
        out=[]
        for sub in subs:
            p=lib.paired([g for g in B if pick(g,sub)],[g for g in C if pick(g,sub)])
            if not p['n']: continue
            se=100*math.sqrt(max(p['rescued']+p['lost'],1))/p['n']
            out.append('%s n=%d base %d cand %d rescued %d lost %d net %+d (%.1f%% ± %.1f) p=%.3f | %.1f%% -> %.1f%%'%(
                sub,p['n'],p['base'],p['cand'],p['rescued'],p['lost'],p['rescued']-p['lost'],
                100*(p['rescued']-p['lost'])/p['n'],se,sign(p['rescued'],p['lost']),100*p['base']/p['n'],100*p['cand']/p['n']))
        print(arm+'\n   '+'\n   '.join(out),flush=True)
if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],sys.argv[3].split(','),sys.argv[4].split(',') if len(sys.argv)>4 else ('all',))
