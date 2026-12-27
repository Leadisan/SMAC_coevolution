"""Additional retrospective check. No model selection based on the holdout."""
from score import *

def probe():
    rows=[]
    y={k:[] for k in ['feedback','precommit','role_only','single_gap','joint','uniform','feedback_parent','joint_old_peers','feedback_old_peers','joint_route_joint','joint_route_feedback','joint_route_precommit','base_route_joint','base_route_feedback','base_route_precommit']+['alt_'+r for r in ROLES]}
    calls=[]
    for s in SEEDS:
        d=seedpath(s)
        r=OUT/'panels'/str(s)
        records=load(r/'report.json')['traces']
        a=load(d/'precommit_choice.json')
        b=load(d/'feedback_choice.json')
        for label in ['r1','feedback_choice','precommit_choice']:
            calls.append(load(d/'calls'/label/'accepted.json')['receipt'])
        old=load(d/'base.json')['dev'][a['plan']]['missing_only']
        new=load(d/'joint.json')['dev'][a['plan']]['missing_only']
        rule=ROLES[int(np.argmax(new))]
        for k in y:
            q=records[k if k!='single_gap' else 'alt_'+rule]
            path=r/q['file']
            with np.load(path)as x:
                v=x['events'][:,3]<=10
                assert v.sum()==q['wins']
                y[k].append(v)
        row=dict(seed=s,pre=a['focus'],feedback=b['focus'],rule=rule,old_gap=old,new_gap=new)
        for k in y:row[k+'_wins']=int(y[k][-1].sum())
        rows.append(row)
    mat={k:np.stack(v).astype(int) for k,v in y.items()}
    flag=np.array([r['pre']!=r['feedback'] for r in rows])
    z=mat['feedback']-mat['precommit']
    diff=mat['feedback'].sum(1)-mat['precommit'].sum(1)
    n=int((diff!=0).sum())
    m=min(int((diff>0).sum()),int((diff<0).sum()))
    p=min(1,2*sum(math.comb(n,i) for i in range(m+1))/2**n)
    rec=dict(posthoc=True,description='Hold the precommitted schedule and training reward fixed. Pick the largest count of missing-only local goals in joint dev at that schedule. Final schedule reranked as in primary.',
             single_gap_wins=int(mat['single_gap'].sum()),role_matches=int(sum(r['feedback']==r['rule'] for r in rows)),
             role_only_vs_simple=contrast(mat['role_only'],mat['single_gap']),
             simple_vs_pre=contrast(mat['single_gap'],mat['precommit']),feedback_vs_simple=contrast(mat['feedback'],mat['single_gap']),
             net_when_focus_changed=int(z[flag].sum()),net_when_unchanged=int(z[~flag].sum()),
             gpt_calls=len(calls),reported=dict(Counter(str(c['model_reported']) for c in calls)),sign_p=p)
    save_json(OUT/'posthoc.json',rec)
    write(OUT/'diagnostics.csv',rows)
    print(rec)
if __name__=='__main__':probe()
