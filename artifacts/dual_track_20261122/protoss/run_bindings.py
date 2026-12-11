from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from runner import HERE,OLD,BASE,native,job
from inspect_pairs import entire,compare
def run():
    cases=native.read(HERE/'binding_cases.json');jobs=[]
    for c in cases:
        for p in range(2):
            for t in range(2):
                a=f"bind_{c['i']}_{p}_{t}"
                files=native.read(native.arm_path('initiative'))['sources'].copy()
                for f in ['bound_replay.py','binding_cases.json']:files.update(native.frozen(HERE/f))
                native.write(native.arm_path(a),dict(module=str((HERE/'bound_replay.py').relative_to(native.ROOT)),variant=a,sources=files))
                jobs.append(('learn',a,c['i']))
    with ProcessPoolExecutor(2) as pool:
        for _ in pool.map(job,jobs):pass
    reports=[]
    for c in cases:
        i=c['i'];base=entire(OLD,'learn',BASE,i,True)
        variants={}
        for j in range(2):
            for k in range(2):
                a=f'bind_{i}_{j}_{k}';ev=entire(HERE,'learn',a,i);diff=compare(base,ev);at=c['step']-1
                for x,y in zip(base[1][:at],ev[1][:at]):
                    assert x['actions']==y['actions'] and x['before']==y['before']
                np=ev[1][at]['tactic']['binding'];meta=[(r['step'],r['actions'],r.get('tactic',{})) for r in ev[1][at:at+5]]
                diff.update(factor_front=j,factor_target=k,binding=np,window=meta,initial=base[0]['initial_state_sha256'])
                variants[a]=diff
        out=dict(case=c,base=base[0]['outcome'],variants=variants)
        if i==10:
            r0=entire(HERE,'learn','guarded',i);rr=entire(HERE,'learn','bind_10_0_0',i)
            out['original_guarded_full_action_parity']=([v['actions'] for v in r0[1]]==[v['actions'] for v in rr[1]]) and r0[0]['outcome']==rr[0]['outcome']
            assert out['original_guarded_full_action_parity']
        reports.append(out)
    native.write(HERE/'binding_factorial.json',reports)
    for report in reports:
        print(report['case']['seed'],[(k,x['new'],x['changed'],x['binding']['lead_can_fire'],x['binding']['lead_points']) for k,x in report['variants'].items()])
if __name__=='__main__':run()
