from concurrent.futures import ProcessPoolExecutor
from inspect_pairs import compare,entire,summarize
from runner import native,HERE,OLD,BASE,job
SCENES=(10,13,22)
ARMS=('first_only','omit_first')
def study():
    for a in ARMS:
        sources=native.read(native.arm_path('initiative'))['sources'].copy();sources.update(native.frozen(HERE/'surgery_policy.py'))
        native.write(native.arm_path(a),dict(module=str((HERE/'surgery_policy.py').relative_to(native.ROOT)),variant=a,sources=sources))
    with ProcessPoolExecutor(2) as pool:
        for _ in pool.map(job,[('learn',a,i) for i in SCENES for a in ARMS]):pass
    evidence=[]
    for i in SCENES:
        base=entire(OLD,'learn',BASE,i,True)
        native_rows={}
        for a in ('raw','guarded',*ARMS):
            cand=entire(HERE,'learn',a,i);native_rows[a]=compare(base,cand);native_rows[a]['bound_history']=[(rec['step'],rec['actions'],rec.get('tactic',{})) for rec in cand[1] if rec.get('tactic',{}).get('handoff')]
        evidence.append(native_rows)
    native.write(HERE/'development_surgery.json',evidence)
    for row in evidence:print(row['raw']['seed'],[(a,x['old'],x['new']) for a,x in row.items()])
if __name__=='__main__':study()
