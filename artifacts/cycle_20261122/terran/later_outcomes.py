"""Compare real R3 role and lower-skill arms without replaying structurally identical no-Medivac branches."""
from summary import P,rows,gettrace,features
from audit_results import compare
from collections import Counter
import json,random
def main():
    s='R3';med=[i for i in range(1,97) if features(gettrace(s,'champ',i)[0])['med']]
    x={}
    for arm in ['safety_fire','safety_all']:
        d=compare(s,arm,'support_shot',med);base=rows(s,'support_shot');x[arm]=dict(eligible_medical=d['stats']['all'],other_identical=96-len(med),total_wins=sum(q['outcome']=='win' for q in base.values())+d['stats']['all']['gain']-d['stats']['all']['lost'])
    ids=json.loads((P/'R3_factorial_protocol.json').read_text())['ids']
    results={a:rows(s,a) for a in ('champ','support_shot','role_trial','coord_combo')}
    counts={a:sum(r[i]['outcome']=='win' for i in ids) for a,r in results.items()};pairs={}
    for a,b in [('support_shot','champ'),('role_trial','champ'),('coord_combo','role_trial'),('coord_combo','support_shot')]:
        paired=compare(s,a,b,ids);pairs[a+'_vs_'+b]=paired['stats']['all']
        (P/f'R3_factorial_{a}_vs_{b}.json').write_text(json.dumps(paired,indent=2))
    fa=[]
    for i in ids:
        w=[int(results[a][i]['outcome']=='win') for a in results];fa.append(w[3]-w[2]-w[1]+w[0])
    rng=random.Random(77913);bs=sorted(sum(rng.choices(fa,k=len(fa)))/len(fa) for k in range(10000))
    complete=compare(s,'support_shot','champ',list(range(1,97)))['stats']['all']
    q=dict(full_champion_comparison=complete,medical_guard=x,factorial=dict(n=len(ids),wins=counts,interaction=sum(fa)/len(fa),paired_bootstrap95=[bs[249],bs[9749]],pairs=pairs))
    (P/'R3_comparisons.json').write_text(json.dumps(q,indent=2));print(q)
if __name__=='__main__':main()
