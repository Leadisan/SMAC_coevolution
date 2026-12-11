from analyze import *
from feedback import summarize
from collections import defaultdict
def audit(s,a,b,subset=None):
    gs=[get(s,k) for k in (a,b)];ids=sorted(set(gs[0])&set(gs[1]));ids=[i for i in ids if subset is None or i in subset];st=defaultdict(list);changed=0
    for i in ids:
        t=trace(s,a,i);u=trace(s,b,i);ctx=init(t);v=[gs[0][i]['outcome']=='win',gs[1][i]['outcome']=='win']
        for k in ('all','tight' if ctx['compact'] else 'spread','with_bane' if ctx['bane'] else 'no_bane'):st[k].append(v)
        if any(p[3]!=q[3] for p,q in zip(t,u)):changed+=1
    return {k:dict(n=len(rows),old=sum(x[0] for x in rows),new=sum(x[1] for x in rows),gain=sum(not x[0] and x[1] for x in rows),loss=sum(x[0] and not x[1] for x in rows)) for k,rows in st.items()},changed
if __name__=='__main__':
    for a in sys.argv[3:]:print(a,audit(sys.argv[1],sys.argv[2],a))
