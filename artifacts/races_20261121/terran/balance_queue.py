"""Interleave held-out and development tasks without exceeding eleven SC2 processes."""
from queue_games import connect
from collections import deque
def balance():
    q=connect();q.execute('begin immediate')
    jobs=q.execute("select stage,arm,idx from jobs where status='pending'").fetchall()
    def dev_priority(row):
        s,a,i=row
        rank={'D4':0,'D3':0,'D2':1,'D1':2}[s]
        if a=='filtered':rank=2
        return rank,i,a,s
    dev=deque(sorted([r for r in jobs if r[0][0]=='D'],key=dev_priority))
    by={}
    for s in ['H1','H2','H3']:
        by[s]=deque(sorted([r for r in jobs if r[0]==s],key=lambda r:(r[2],r[1])))
    full=[]
    while any(by.values()):
        for s in by:
            if by[s]:full.append(by[s].popleft())
    full=deque(full);rank=100
    while dev or full:
        for _ in range(8):
            if full:
                r=full.popleft();q.execute('update jobs set priority=? where stage=? and arm=? and idx=?',(rank,*r));rank+=1
        for _ in range(3):
            if dev:
                r=dev.popleft();q.execute('update jobs set priority=? where stage=? and arm=? and idx=?',(rank,*r));rank+=1
    q.commit();q.close()
if __name__=='__main__':balance()
