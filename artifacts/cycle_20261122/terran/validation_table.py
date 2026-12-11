"""Compare previously registered executable branches to B over the same prospective natural 96-game subset."""
import json,random,math
from summary import P,rows,gettrace
from audit_results import verify
from confirm import wilson

def summary(ds,seed=85103):
 n=len(ds);b=sum(x['base'] for x in ds);w=sum(x['new'] for x in ds);off=[int(x['new'])-int(x['base']) for x in ds];g=off.count(1);l=off.count(-1);rng=random.Random(seed);boot=sorted(sum(rng.choices(off,k=n))/n for _ in range(5000));
 return dict(n=n,base=b,wins=w,rate=w/n,CI=wilson(n,w),gain=g,lost=l,exact_p=min(1,2*sum(math.comb(g+l,j) for j in range(min(g,l)+1))/2**(g+l)),difference=(g-l)/n,paired_bootstrap95=[boot[124],boot[4874]])

def main():
 st='R5';e=json.loads((P/'panels'/f'{st}.json').read_text())['episodes'];sources=['join_line','champ','enroll_startfit','medical_contact','first_contact','contest_heal','volley_return','enroll_risk1'];rr={a:rows(st,a) for a in sources}; rows_out={}
 for name in ['enroll_startfit','first_contact_package','contest_heal','volley_return','enroll_risk1']:
  records=[]
  for i in range(33,129):
   med='medivac' in e[i-1]['episode_config']['team_gen']['ally_team'];control='join_line' if med else 'champ';arm=({'first_contact_package':('medical_contact' if med else 'first_contact'),'contest_heal':('contest_heal' if med else 'champ'),'volley_return':('join_line' if med else 'volley_return'),'enroll_risk1':('enroll_risk1' if med else 'champ')}).get(name,name)
   for a in set([control,arm]):assert i in rr[a],(i,a)
   old,ot=verify(st,control,i,e[i-1]);new,nt=verify(st,arm,i,e[i-1]);assert old['initial']==new['initial'];diff=None
   for j,(p,q) in enumerate(zip(ot,nt),1):
    assert p['allies']==q['allies'] and p['enemies']==q['enemies'] and p['masks']==q['masks']
    if p['actions']!=q['actions']:diff=j;break
   if diff is None:assert old['outcome']==new['outcome'] and len(ot)==len(nt)
   records.append(dict(i=i,seed=e[i-1]['sc2_seed'],medical=med,arm=arm,base_source=control,base=old['outcome']=='win',new=new['outcome']=='win',first_difference=diff,structural_identity=arm==control))
  rows_out[name]=dict(all=summary(records),medical=summary([r for r in records if r['medical']]),ground=summary([r for r in records if not r['medical']]),actual_native_pairs=sum(not r['structural_identity'] for r in records),rows=records)
 (P/'R5_candidates_vs_B.json').write_text(json.dumps(rows_out,indent=2));print({k:v['all'] for k,v in rows_out.items()})
if __name__=='__main__':main()
