"""Make a plan manifest only. Do not write to a run, train, or call a model."""
from evidence import *
def run():
    plans=[]
    for domain,first,n,per_step,wt,field,parent in [
        ('craft',32101,12,55296,'npz','model','origin'),
        ('smac',31101,18,6144,'pt','ck','parent_model')]:
        for seed in range(first,first+n):
            d=P9/domain/str(seed)
            start=load(d/'init1.json')
            assert sha(d/('init1.'+wt))==start[field]
            names={h['name'] for h in start['bank']}
            c={}
            for label,old,plan in [('F','112','joint2'),('O','open2','open2')]:
                f=d/'plans'/(plan+'.json')
                p=load(f)
                node=load(d/(old+'.json'))
                assert node[parent]==start[field] and node['parent']=='init1'
                assert node['bank']==start['bank']+p['invent']
                assert sum(k['steps']for k in node['ledger'])==per_step
                assert all(v['name'] in names for key in ('route','revise_gate')for v in p[key])
                assert sha(d/(old+'.'+wt))==node[field]
                c[label]=(p,node,sha(f),old)
            a,b=[c[t][1]for t in 'FO']
            if domain=='smac':
                assert a['rng']==b['rng']==seed*100+2
                assert all((x['seed'],x['initial_state_hash'])==(y['seed'],y['initial_state_hash'])
                           for x,y in zip(a['training_resets'],b['training_resets']))
                schedule=dict(rng=a['rng'],first_layout=a['training_resets'][0]['seed'])
            else:
                def keys(node):return [{k:u[k] for k in ('batch','rng','panel')}for u in node['ledger']]
                assert keys(a)==keys(b)
                schedule=keys(a)
            for t,h in ['FF','FO','OF','OO']:
                tac={k:c[t][0][k]for k in ['revise_gate','route','priority']}
                bank=start['bank']+c[h][0]['invent']
                if t==h:
                    assert c[t][1]['tactics']==tac and c[t][1]['bank']==bank
                plans.append(dict(domain=domain,seed=seed,arm=t+h,parent='init1',parent_sha=start[field],
                    T_plan_sha=c[t][2],D_plan_sha=c[h][2],joint_steps=per_step,
                    existing_node=c[t][3] if t==h else None,schedule=schedule,bank=bank,tactics=tac))
    f=OUT/'exchange_plans.jsonl'
    assert len(plans)==120 and sum(x['existing_node'] is None for x in plans)==60
    f.write_text(''.join(json.dumps(v,ensure_ascii=False,sort_keys=True)+'\n' for v in plans))
    print('checkpoints verified for 30 teams. No new training.',sha(f))
if __name__=='__main__':run()
