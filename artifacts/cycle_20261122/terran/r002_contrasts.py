from collections import Counter
import json
from summary import P,features,gettrace,rows
from audit_results import compare
from terminal_effects import window

def shots(t,j,a,h=4):
    seq=[]
    for x in t[j:j+h+1]:
        if a not in x['allies']:break
        seq.append(x['allies'][a][3])
    return dict(cooldowns=seq,release=[c>max(0,p-8)+.5 for p,c in zip(seq,seq[1:])])
def main():
    st='R1';ids=[i for i in range(1,97) if features(gettrace(st,'champ',i)[0])['med']]
    for a in ['glm_now','glm_later']:compare(st,a,'champ',ids)
    r={a:rows(st,a) for a in ('champ','glm_now','glm_later')};summ={a:Counter() for a in r};examples=[]
    for i in ids:
        t={a:gettrace(st,a,i) for a in r}
        for a in r:summ[a]['wins']+=r[a][i]['outcome']=='win'
        j=next((k for k,x in enumerate(t['glm_now']) if x['mode'].startswith('matrix_now_')),None)
        if j is None:continue
        name=t['glm_now'][j]['mode'];_,_,actor,target=name.split('_')
        for a in ['champ','glm_later']:
            for x,y in zip(t['glm_now'][:j+1],t[a][:j+1]):assert x['allies']==y['allies'] and x['enemies']==y['enemies'] and x['masks']==y['masks']
            assert all(x['actions']==y['actions'] for x,y in zip(t['glm_now'][:j],t[a][:j]))
        assert t['glm_later'][j]['actions']==t['champ'][j]['actions'];assert t['glm_later'][j]['mode']=='matrix_wait_'+actor+'_'+target
        diff=[k for k,(x,y) in enumerate(zip(t['glm_now'][j]['actions'],t['champ'][j]['actions'])) if x!=y];assert diff==[int(actor[1:])]
        shown={a:shots(t[a],j,actor) for a in r};minimum=min(len(v['release']) for v in shown.values())
        counterfactual={a:dict(outcome=r[a][i]['outcome'],shots=shown[a],window=window(t[a],j+1)) for a in r}
        for a in r:
            summ[a]['opportunities']+=1;summ[a]['opportunity_wins']+=r[a][i]['outcome']=='win'
            summ[a]['four_releases_common']+=sum(shown[a]['release'][:minimum]);summ[a]['common_intervals']+=minimum
            if minimum:summ[a]['next_release']+=shown[a]['release'][0]
        executed_later=bool(j+1<len(t['glm_later']) and t['glm_later'][j+1]['mode'].startswith('matrix_delayed_'+actor+'_'))
        summ['glm_later']['executed_at_following_step']+=executed_later
        examples.append(dict(scene=i,seed=r['champ'][i]['seed'],step=j+1,actor=actor,target=target,original=t['champ'][j]['actions'],immediate=t['glm_now'][j]['actions'],executed_later=executed_later,branches=counterfactual))
    out=dict(race='terran',split='R1',sample=len(ids),summary=summ,examples=examples)
    (P/'R1_shot_timing_matrix.json').write_text(json.dumps(out,indent=2));print({a:dict(d) for a,d in summ.items()})
if __name__=='__main__':main()
