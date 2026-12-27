from core import *
from vec import StrictVec
v=StrictVec(N,base_seed=834200)
try:
    for seed in (4510000,4510000):
        o,st,av,rows=reset(v,seed)
        a=[m['initial_state_hash'] for m in rows]
        print(a[0],[round(m['initial_gap'],1)for m in rows])
        if 'h' in globals():assert h==a
        h=a
finally:v.close()
