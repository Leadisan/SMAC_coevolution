from audit import HERE,read,write,sha,get_trace,compare,local_window,result_type
from pathlib import Path
def visible_health(frame,e):
    return frame['enemies'].get(e,[None,None,None])[2]
def main():
    cases=read(HERE/'surgery_cases.json')
    rows=[]
    for i,c in enumerate(cases,1):
        k=c['step']-1;old=Path(c['source']);ex=get_trace(old/'trace.json.gz')
        basepath=HERE/'games/Binding/binding_base'/f'{i:03}';ref=get_trace(basepath/'trace.json.gz')
        assert read(basepath/'result.json')['initial']==read(old/'result.json')['initial']
        assert compare(ref,ex) is None
        assert read(basepath/'result.json')['outcome']==c['old']
        opts=[]
        for arm in ['binding_base','binding_actor','binding_target','binding_both']:
            dest=HERE/'games/Binding'/arm/f'{i:03}';r=read(dest/'result.json')
            assert r['source']==read(HERE/'locks'/(arm+'.json'))
            assert r['scenario']==c['episode']['sha256'] and r['seed']==c['seed']
            assert r['initial']==read(basepath/'result.json')['initial']
            assert sha(dest/'trace.json.gz')==r['trace_sha'] and sha(dest/'episode.SC2Replay')==r['replay_sha']
            tr=get_trace(dest/'trace.json.gz');pt=compare(ref,tr)
            if arm!='binding_base':assert pt and pt['step']==c['step']
            assert all(all(mask[n] for mask,n in zip(w['masks'],w['actions'])) for w in tr)
            assert all(f['mode']==g['mode'] for f,g in zip(tr[:k],ref[:k]))
            assert not any(w['mode'].startswith('single_assignment_') for j,w in enumerate(tr) if j!=k)
            z=tr[min(len(tr)-1,k+4)]
            opts.append(dict(arm=arm,outcome=result_type(r['outcome']),result_path=str((dest/'result.json').relative_to(HERE)),
                actions=tr[k]['actions'],effective_roles=tr[k]['mode'],four_step=local_window(tr,k,[c['owner'],c['alternative_owner']]),
                target_hp_at_four={e:visible_health(z,e) for e in [c['old_target'],c['new_target']]},
                turn1_delta_positions={a:[round(v-u,4) for v,u in zip(tr[k+1]['allies'][a][1],tr[k]['allies'][a][1])] if a in tr[k+1]['allies'] else None for a in [c['owner'],c['alternative_owner']]},
                errors=r['errors']))
        assert len({tuple(v['actions']) for v in opts})==4
        rows.append(dict(seed=c['seed'],step=c['step'],masks=c['masks'],owner=c['owner'],alternative_owner=c['alternative_owner'],
               old_target=c['old_target'],old_hp=c['old_hp'],new_target=c['new_target'],new_hp=c['new_hp'],previous_shooter=c['previous_shooter'],
               background=c['background'],baseline_full_reproduction=True,grid=opts))
    write('binding_audit.json',rows)
    print([(r['seed'],[c['outcome'] for c in r['grid']]) for r in rows])
if __name__=='__main__':main()
