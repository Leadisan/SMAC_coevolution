from study import *
if __name__=='__main__':
 jobs=[]
 for i in range(1,65):
    for s in ('learn','check'):
        jobs.extend((s,a,i) for a in ('protected_quorum','finish_chain'))
 run(jobs,6)
