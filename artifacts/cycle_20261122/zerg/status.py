from data import *
from collections import Counter
import sys
short=len(sys.argv)>1
for s in ['train','refine','dev','blinddev']:
    info=[]
    for p in (D/'games'/s).glob('*'):
        if not p.name.startswith(('relay','corridor','impact','critic','salvo','trained','graph_lock','joint_focus','gate_','lock_')):continue
        a=st(s,'forecast',p.name);info.append((p.name,a['n'],a['old'],a['win']))
    print(s,sorted(info,key=lambda v:v[3]-v[2],reverse=True)[:5 if short else None])
for p in ('branches','macrobranches','lockbranches'):
    files=list((D/p/'train').glob('*/*.json'));print(p,len(files),len(set(x.parent.name for x in files)))
print('formal receipts without outcomes',{f.name:len(list(f.glob('*/result.json'))) for f in (D/'games/confirm').glob('*')})
