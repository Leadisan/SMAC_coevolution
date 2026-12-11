"""Confirm a frozen candidate on equal-weight, separately reported 100-scene strata."""
from audit_results import compare,sha
from summary import rows, P
from math import sqrt,comb
import statistics,random,json,sys
def wilson(n,w):
    z=1.96;p=w/n;d=1+z*z/n
    return [(p+z*z/(2*n)+j*z*sqrt(p*(1-p)/n+z*z/(4*n*n)))/d for j in (-1,1)]
def verify_source(path):
    checks=json.loads(path.read_text())
    root=P.parents[2]
    for name,h in checks.items():assert sha(root/name)==h,(name,path)
def confirm(prefix,arm,base_arm="champ",filename=None):
    frozen=json.loads((P/f'{prefix}_freeze.json').read_text())
    assert frozen['arm']==arm and frozen['candidate_lock']==sha(P/'locks'/f'{arm}.json')
    verify_source(P/'locks'/f'{base_arm}.json');verify_source(P/'locks'/f'{arm}.json')
    allrow=[];info={};err=0
    for k in range(1,4):
        st=prefix+str(k);m=P/'panels'/f'{st}.json'
        assert frozen['manifests'][st]==sha(m)
        for a in [base_arm,arm]:
            rr=rows(st,a);assert len(rr)==100 and all(x['source']==json.loads((P/'locks'/(a+'.json')).read_text()) for x in rr.values())
            err+=sum(x['errors'] for x in rr.values())
        d=compare(st,arm,base_arm,list(range(1,101)));allrow.append(d['episodes']);info[st]=d['stats']['all']
    allids=[r['seed'] for group in allrow for r in group];assert len(set(allids))==300
    wins=sum(x['new_wins'] for x in info.values());base=sum(x['base_wins'] for x in info.values());g=sum(x['gain'] for x in info.values());l=sum(x['lost'] for x in info.values())
    dr=sum(x['new_draw_timeout'] for x in info.values());offs=[[int(r['after']=='win')-int(r['before']=='win') for r in grp] for grp in allrow]
    rng=random.Random(419027);sample=sorted(sum(sum(rng.choices(group,k=len(group))) for group in offs)/300 for k in range(10000))
    result=dict(primary='Point win rate strictly above 90%; report intervals separately.',blocks=info,pooled=dict(n=300,base_wins=base,wins=wins,base_wilson=wilson(300,base),wilson95=wilson(300,wins),gain=g,lost=l,paired_risk_difference=(g-l)/300,stratified_paired_bootstrap95=[sample[249],sample[9749]],paired_exact_p=min(1,2*sum(comb(g+l,x) for x in range(min(g,l)+1))/2**(g+l)),draw_or_timeout=dr,engine_command_errors=err),formal_seeds=allids,training_model=frozen,comparator=base_arm)
    (P/(filename or f'{prefix}_confirmation.json')).write_text(json.dumps(result,indent=2));print(result['blocks'],result['pooled'])
if __name__=='__main__':confirm(*sys.argv[1:])
