"""Verify exact selector parity when GLM's four-beat terminal coefficient is disabled."""
from ctypes import CDLL, POINTER, c_double, c_int
from pathlib import Path
import gzip, json, math
HERE=Path(__file__).resolve().parent
paths=sorted((HERE.parents[2]/'artifacts/cycle_20261122/protoss/games/learn/giant_cover_switch').glob('*/1/trace.jsonl.gz'))[:12]
libs=[CDLL(str(HERE/f)) for f in ['native_physics.so','contact_physics.so']]
for u in libs:u.select_protoss.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double)]
count=changed=0
for path in paths:
    with gzip.open(path,'rt') as f:
        for k,line in enumerate(f):
            row=json.loads(line)
            if k%4 or not row['visible_enemies']:continue
            board=(c_double*70)();follow=(c_int*5)(*[-1]*5);kinds={73:1,74:2,4:3};radii={73:.5,74:.625,4:1}
            for side,units in ((0,row['allies']),(5,row['visible_enemies'])):
                for key,(kind,p,h,sh,cd) in units.items():
                    i=int(key[1:]);off=7*(side+i)
                    board[off:off+7]=[*p,h,sh,cd or 0,kinds[kind],radii[kind]]
                    if side:follow[i]=int(min(row['allies'],key=lambda a:math.dist(p,row['allies'][a][1]))[1:])
            legal=(c_int*55)(*(x for arr in row['masks'] for x in arr));orig=(c_int*5)(*row['actions']);res=[]
            for lib in libs:
                out=(c_int*5)();gain=c_double();lib.select_protoss(board,legal,orig,follow,6,out,gain)
                res.append((list(out),gain.value))
            assert res[0]==res[1]
            changed+=res[0][0]!=list(orig);count+=1
out={'unique_scenario_trajectories':len(paths),'observations':count,'selector_overrides':changed,'identical_actions_and_scores':True}
(HERE/'development/contact_disabled_parity.json').write_text(json.dumps(out,indent=2));print(out)
