from summary import *
from audit_results import compare
from roster_fit import choose
def main():
    st='R2';n=64;cfg=json.loads((P/'enroll_roster1.json').read_text());cfgtrees=cfg['trees']
    ids=[i for i in range(1,n+1) if features(gettrace(st,'champ',i)[0])['med']]
    stats=compare(st,'crossfire','champ',ids)['stats']['all'];rr={a:rows(st,a) for a in ['crossfire','support_shot','champ']};results={}
    for k,t in cfgtrees.items():
        cnt=Counter()
        for i in range(1,n+1):
            f=features(gettrace(st,'champ',i)[0]);a=choose({k:t},f);route='support_shot' if a=='fire_trial' else a
            r=rr[route][i];cnt['wins']+=r['outcome']=='win';cnt[route]+=1
        results[k]=dict(cnt)
    d=dict(training_seeds=results,n_test_scenarios=n,testing_split=st,shared_policy_outputs=True,crossfire_medical=stats)
    (P/'R2_training_seeds.json').write_text(json.dumps(d,indent=2));print(d)
if __name__=='__main__':main()
