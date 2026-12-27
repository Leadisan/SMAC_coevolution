from score import *
def main():
    rows=[]
    old_vs_new=[]
    pre_vs_adapt=[]
    origin=[]
    for s in SEEDS:
        d=seedpath(s)
        dr=OUT/'reversal'/str(s)
        rec=load(dr/'record.json')
        v=rec['rows']
        a=load(d/'precommit_choice.json')['focus']
        b=load(d/'feedback_choice.json')['focus']
        row=dict(seed=s,pre=a,adaptive=b)
        results={}
        for k,m in v.items():
            p=dr/(k+'.npz')
            assert sha(p)==m['sha']
            with np.load(p) as f:
                results[k]=(f['events'][:,3]<=10).astype(int)
                assert results[k].sum()==m['test']
                assert int((f['dev_events'][:,3]<=10).sum())==m['dev']
        for stage in ('base','joint'):
            for pan in ('dev','test'):
                rank=sorted(ROLES,key=lambda role:-v[stage+'_'+role][pan])
                row[stage+'_'+pan+'_best']=rank[0]
                row[stage+'_'+pan+'_lead']=v[stage+'_'+rank[0]][pan]-v[stage+'_'+rank[1]][pan]
            for role in ['as_is']+ROLES:
                row[stage+'_'+role]=int(results[stage+'_'+role].sum())
        old_vs_new.append([results['joint_'+row[stage+'_dev_best']] for stage in ('base','joint')])
        pre_vs_adapt.append([results['joint_'+role] for role in (a,b)])
        origin.append([results['base_'+role] for role in (a,b)])
        rows.append(row)
    x,y,z=[np.stack(p)for p in (old_vs_new,pre_vs_adapt,origin)]
    out=dict(dev_switched=sum(r['base_dev_best']!=r['joint_dev_best'] for r in rows),test_switched=sum(r['base_test_best']!=r['joint_test_best'] for r in rows),
             replicated_switch=sum(r['base_dev_best']!=r['joint_dev_best'] and all(r[k+'_dev_best']==r[k+'_test_best'] for k in ['base','joint'])for r in rows),
             fixed_plan_role=contrast(y[:,1],y[:,0]),old_fixed_plan_role=contrast(z[:,1],z[:,0]),
             preference_change=interactions(y[:,1]-y[:,0]-z[:,1]+z[:,0]),
             compare_dev_picks_on_joint=contrast(x[:,1],x[:,0]))
    write(OUT/'reversal.csv',rows)
    save_json(OUT/'reversal.json',out)
    print(out)
if __name__=='__main__':main()
