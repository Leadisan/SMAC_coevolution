"""Learn the starting domain in which the paired rendezvous should actually be called."""
import gzip,json,math
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
THRESHOLDS={'protected_type':[4,73],'distance_nearest':[8,10,12],'distance_second':[10,14,18],'helper_gap':[2,5],'ranged_helpers':[0,1],'visible':[0,1,2],'close_threats':[0,1],'helpers_subjected':[0,1],'team_stalkers':[2,3],'own_giants':[0,1],'rally_offset':[3,5,7],'flank_to_edge':[3,6]}
RANGE={4:7,73:.1,74:6};RADIUS={4:1,73:.5,74:.625}
def features(own,foe):
    peers={a:sorted((math.dist(p,q),b) for b,(k,q) in own.items() if b!=a) for a,(_,p) in own.items()}
    hero=max(own,key=lambda a:peers[a][0][0]);kind,p=own[hero]
    pack=peers[hero][:2];helpers=[own[b] for _,b in pack]
    def count(fighter):
        k,xy=fighter
        return sum(math.dist(xy,q)<=RANGE[v]+RADIUS[k]+RADIUS[v]+1.6 for v,q in foe.values())
    mid=tuple(sum(z[1][i] for z in helpers)/2 for i in (0,1))
    return {'protected_type':kind,'distance_nearest':pack[0][0],'distance_second':pack[1][0],'helper_gap':pack[1][0]-pack[0][0],'ranged_helpers':sum(k!=73 for k,q in helpers),'visible':len(foe),'close_threats':count(own[hero]),'helpers_subjected':sum(count(b)>0 for b in helpers),'team_stalkers':sum(k==74 for k,q in own.values()),'own_giants':sum(k==4 for k,q in own.values()),'rally_offset':math.dist(p,mid)*.55,'flank_to_edge':min(p[0],p[1],32-p[0],32-p[1])}
def fit(rows,depth=2):
    saved=sum(r['outcome_delta']>0 for r in rows);lost=sum(r['outcome_delta']<0 for r in rows)
    score=max(0.,saved-lost-.6*math.sqrt(saved+lost)-.5)
    best=score;selected={'take':score>0,'support':len(rows),'saved':saved,'lost':lost}
    if depth==0:return best,selected
    for name,cuts in THRESHOLDS.items():
        for v in cuts:
            l=[r for r in rows if r['features'][name]<=v];q=[r for r in rows if r['features'][name]>v]
            if min(len(l),len(q))<8:continue
            lscore,ln=fit(l,depth-1);qscore,qn=fit(q,depth-1)
            if lscore+qscore-1.1>best:
                best=lscore+qscore-1.1;selected={'feature':name,'limit':v,'yes':ln,'no':qn}
    return best,selected
def use(tree,x):
    while 'take' not in tree:tree=tree['yes'] if x[tree['feature']]<=tree['limit'] else tree['no']
    return tree['take']
def collect():
    rows=[]
    for split,count in [('learn',96),('train1',24),('train2',24),('train3',24)]:
        for i in range(1,count+1):
            orig=HERE.parents[2]/'artifacts/cycle_20261122/protoss/games' if split=='learn' else HERE.parent/'trials/games'
            base=orig/split/'giant_cover_switch'/f'{i:03}'/'1';alt=HERE/'development/games'/split/'isolated_meet'/f'{i:03}'/'1'
            if not (alt/'result.json').is_file():continue
            def record(p):return json.loads((p/'result.json').read_text())['episode']
            old,new=record(base),record(alt)
            assert old['initial_state_sha256']==new['initial_state_sha256']
            with gzip.open(alt/'trace.jsonl.gz','rt') as f:frames=list(map(json.loads,f))
            if not any(x['tactic'].get('events') for x in frames):continue
            sl=frames[0];own={a:(u[0],u[1]) for a,u in sl['allies'].items()};foes={e:(v[0],v[1]) for e,v in sl['visible_enemies'].items()}
            rows.append({'split':split,'index':i,'features':features(own,foes),'outcome_delta':int(new['outcome']=='win')-int(old['outcome']=='win')})
    return rows
def main():
    if sum(1 for _ in (HERE/'development/games/learn/isolated_meet').glob('*/complete.json'))<96:raise SystemExit('awaiting full frozen archive')
    rows=collect();tree=fit(rows)[1]
    def measure(selected):return {'opportunities':len(selected),'saved':sum(r['outcome_delta']>0 for r in selected),'lost':sum(r['outcome_delta']<0 for r in selected)}
    groups={}
    for g in ['learn','train1','train2','train3']:
        trial=[r for r in rows if r['split']==g];fit_tree=fit([r for r in rows if r['split']!=g])[1]
        groups[g]={'gated':measure([r for r in trial if use(fit_tree,r['features'])]),'raw':measure(trial),'tree':fit_tree}
    result={'training_scenarios':168,'unchanged_scenarios':168-len(rows),'raw':measure(rows),'training':measure([r for r in rows if use(tree,r['features'])]),'leave_batch_out':groups,'tree':tree}
    (HERE/'meet_gate.json').write_text(json.dumps(result,indent=2));(HERE/'development/meet_labels.json').write_text(json.dumps(rows,indent=2))
    print(result['raw'],result['training'],tree,{k:v['gated'] for k,v in groups.items()})
if __name__=='__main__':main()
