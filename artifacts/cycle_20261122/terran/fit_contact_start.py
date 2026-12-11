"""Fit a single constrained start decision per own-medical condition from whole-game binary treatment effects."""
from collections import Counter
import json,math,random,sys
from contact_predicate import RULES,allows
from start_cover_audit import choose
from summary import P,gettrace,rows

def features(st,i,ctrl,point):
    frame=gettrace(st,ctrl,i)[point['step']-1];actor=point['actor'];u=frame['allies'][actor];radii={48:.375,51:.5625,54:.75};n=0
    for e,v in frame['enemies'].items():
        if v[0]!=54 and math.dist(v[1],u[1])<=(5 if v[0]==48 else 6)+radii[u[0]]+radii[v[0]]+.45:n+=1
    return (point['step'],u[3],point['legal'],n)

def data(st,lo=1,hi=999):
    out=[];panel=json.loads((P/'panels'/f'{st}.json').read_text())['episodes'];rr={a:rows(st,a) for a in ['first_contact','medical_contact','support_shot','champ','join_line']}
    for i,ep in enumerate(panel,1):
        if not lo<=i<=hi:continue
        med='medivac' in ep['episode_config']['team_gen']['ally_team'];a='medical_contact' if med else 'first_contact';c='join_line' if med else ('support_shot' if st=='R4' else 'champ')
        if i not in rr[a] or i not in rr[c]:continue
        _,pt=choose(st,i,a,c);q=features(st,i,c,pt) if pt else None; w=rr[a][i]['outcome']=='win';before=rr[c][i]['outcome']=='win'
        out.append(dict(st=st,i=i,seed=ep['sc2_seed'],med=int(med),features=q,old=before,new=w,net=int(w)-int(before),arm=a,control=c))
    return out

def train(samples,seed):
    rng=random.Random(seed);ids=[x['seed'] for x in samples];n=Counter(rng.choices(ids,k=len(ids)));result={}
    for med in [0,1]:
        best=(-.0001,('never',0));d=[x for x in samples if x['med']==med and x['features']];
        for rule in RULES[1:]:
            subset=[x for x in d if allows(rule,*x['features'])];g=sum(n[x['seed']] for x in subset if x['net']==1);l=sum(n[x['seed']] for x in subset if x['net']==-1);accepted=sum(n[x['seed']] for x in subset)
            if not g or g<=l or accepted<3:continue
            complexity=1 if rule[0] in ('always','never') else 2 if '_or_' in rule[0] or '_and_' in rule[0] else 1
            val=g-1.35*l-.025*accepted-.08*complexity-.18*math.sqrt(g+l)
            if val>best[0]:best=(val,rule)
        result[str(med)]=best[1]
    return result

def main():
    dest=P/'enroll_startfit.json';assert not dest.exists();cfg=json.loads((P/'contact_fit_protocol.json').read_text());samples=sum((data(st) for st in cfg['development']),[]);models={str(s):train(samples,s) for s in cfg['rng']};obj=dict(models=models,training_case_count=len(samples),training_cases=[{'seed':r['seed'],'gain':r['net'],'features':r['features'],'med':r['med']} for r in samples],include=['contact_predicate.py','fit_contact_start.py','contact_fit_protocol.json'],confirmation_range=cfg['validation']);dest.write_text(json.dumps(obj,indent=2));print(models)
if __name__=='__main__':main()
