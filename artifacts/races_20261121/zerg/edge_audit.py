from analyze import *
from collections import Counter
def run(s,a,b,indices=None):
    gd=[get(s,k) for k in (a,b)];ids=sorted(set(gd[0])&set(gd[1]));ids=ids if indices is None else sorted(set(ids)&set(indices));st=Counter();examples=[]
    for i in ids:
        t=trace(s,a,i);u=trace(s,b,i);st['pairs']+=1
        for p,q in zip(t,u):
            if p[1:3]!=q[1:3]:break
            if p[3]==q[3]:continue
            d=p[0];st['games_with_first_diff']+=1
            for j,(x,y) in enumerate(zip(p[3],q[3])):
                if x==y:continue
                unit='u'+str(j);v=p[1][unit];assert v[0]==107
                if d+1>=len(t) or d+1>=len(u) or unit not in t[d+1][1] or unit not in u[d+1][1]:
                    st['censored_died_or_ended']+=1;continue
                def shot(z):return int(z[d+1][1][unit][3]>max(0,v[3]-8)+.26)
                rr,ss=shot(t),shot(u);st['observable']+=1;st['base_fire']+=rr;st['candidate_fire']+=ss
                st['gain_fire']+=ss>rr;st['loss_fire']+=ss<rr
                if len(examples)<12:examples.append([gd[0][i]['seed'],d,unit,x,y,v[3],t[d+1][1][unit][3],u[d+1][1][unit][3],gd[0][i]['outcome'],gd[1][i]['outcome']])
            break
    return dict(st),examples
if __name__=='__main__':
    d={x:run('devB','forecast',x) for x in ('edge_stop','edge_advance')}
    (HERE/'devB_edge_audit.json').write_text(json.dumps(d,indent=2));print({n:r[0] for n,r in d.items()})
