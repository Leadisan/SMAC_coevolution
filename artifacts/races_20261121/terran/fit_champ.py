"""Small whole-game policy tree. Each leaf selects from predeclared mechanism variants on common scenes."""
from summary import P,features,rows,gettrace
import itertools,json
variants={'compact':['salvo','compact_risk','wedge','cover'],'spread':['salvo','intercept','protect']}
def build():
    datasets={x:{arm:rows(x,arm) for arm in set(itertools.chain(*variants.values()))} for x in ('D3','D4')}
    episodes=[]
    for st,limit in [('D3',44),('D4',56)]:
        for i in range(1,limit+1):
            f=features(gettrace(st,'protect',i)[0])
            density='spread' if f['spread'] else 'compact'
            key=density+('_med' if f['med'] else '_no_med')
            wins={}
            for arm in variants[density]:
                wins[arm]=datasets[st][arm][i]['outcome']=='win'
            episodes.append((st,i,key,wins))
    return episodes

def fit(data):
    scores={};leaves={}
    for key in sorted({key for _,_,key,_ in data}):
        arm_order=variants[key.split('_')[0]]
        case=[(st,wins) for st,_,k,wins in data if k==key]
        counts={a:[sum(w[a] for st,w in case if st==stage) for stage in ('D3','D4')] for a in arm_order}
        # Equal vote to each independent development panel, two pseudo-games in each.
        ns=[sum(s==stage for s,w in case) for stage in ('D3','D4')]
        def score(a):return sum((s+1)/(n+2) for s,n in zip(counts[a],ns)),-arm_order.index(a)
        leaves[key]=max(arm_order,key=score);scores[key]={'games':ns,'wins':counts}
    return leaves,scores
if __name__=='__main__':
    data=build();leaves,scores=fit(data)
    checks={}
    for stage in ('D3','D4'):
        other,_=fit([v for v in data if v[0]!=stage])
        vals=[w[other[k]] for s,i,k,w in data if s==stage]
        checks[stage]={'wins':sum(vals),'n':len(vals),'trained_on_other_panel':other}
    totals={stage:sum(w[leaves[k]] for s,i,k,w in data if s==stage) for stage in ('D3','D4')}
    out=dict(leaves=leaves,dev_wins=totals,paired_leaf_evidence=scores,leave_one_panel_out=checks)
    (P/'champ_model.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
