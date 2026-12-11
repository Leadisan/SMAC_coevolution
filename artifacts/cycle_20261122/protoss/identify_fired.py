from history import *
from observed_shot import *
from collections import Counter
if __name__=='__main__':
 h=Counter();examples=[]
 for p,i,(ep,tr) in allrows(full=True):
    ns=sum(sum(1 for e in new_evidence(u,r) if r['visible_enemies'][e][0]==74) for u,r in zip(tr,tr[1:]))
    h[(ep['outcome'],'n')]+=1;h[(ep['outcome'],'with_signal')]+=ns>0;h[(ep['outcome'],'total_signals')]+=ns
 print(h)
