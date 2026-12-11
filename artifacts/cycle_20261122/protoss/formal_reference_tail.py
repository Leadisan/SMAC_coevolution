"""Complete fixed references from the opposite end to avoid long waits on identical head jobs."""
from previous_reference import *
if __name__=='__main__':
 weights=[]
 for k in range(100):
    i=100-k
    for h,r in MAP.items():
        weights.append((r,'protected_quorum',i))
        if k%2==0:weights.append((h,BASE,(k+46)%100+1))
 run(weights,int(sys.argv[1]))
