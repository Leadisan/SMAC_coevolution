"""Fit a timing preference only where new and old direction choices really differed."""
import json
import sys
from pathlib import Path
from learn import CYCLE,digest,save

source=CYCLE/'runtime/narrow_direction_feedback.json'
directory=CYCLE/'learning/capability_feedback'
model=CYCLE/'model/r005'
def changed(j,key):
    return [r for r in j[key] if r['subgroup']=='competition_new_differs']
def example(r):
    return [f"{r['seed']}:{r['step']}",r['distance'],r['n_lower_routes'],r['reference'],r['now'],r['rule'],r['first_diff'],r['p0'],r['one']]

def prepare():
    j=json.loads(source.read_text()); discovery=changed(j,'other_windows')
    assert len({r['seed'] for r in discovery})>1
    directory.mkdir(exist_ok=True);model.mkdir(exist_ok=True)
    prompt=('Development-only SC2 controller review after four timing designs. New direction policy K1 vs unchanged old direction K0. We now investigate a NEW library-specific adjustment: at the first narrow-band opportunity in a game, if K1 really would pick a different direction than K0 for the same actor/target, is there an actionable reason to defer instead of using the improved skill? Comparisons outside those genuinely different states cannot identify this question. One future held-back development comparison uses original paired full games. Gate would need the two frozen policies to preview their intent from decision-time state; do not assume enemy future actions. Within discovery set, all real changed-direction windows with distance 3.3-4.3 are shown. [seed:step,distance,number of safer directions,old direction,new direction,order if deferred,first joint divergence,terminal immediate,terminal delay]. '+json.dumps([example(r) for r in discovery],separators=(',',':'))+'\nActual first-frame orders can agree even if the hidden skill state changes. Intake criteria use paired full-game wins. Choose one simple feature family from distance or n_lower_routes, with le or ge, whose cutoffs can be fitted against these windows, or abstain if the labels do not support learning. Even if you abstain the trainer will compare all four simple threshold families as exploratory fits on these five windows and audit them on the separate developer cohorts with all other games defaulting to immediate. Ties are no preference; when a complete new developer cohort produces no gained/lost wins, return the incumbent. Output concise JSON {"feature":"distance/n_lower_routes/abstain","op":"le/ge","evidence":["exact case id"],"reason":"one matched trajectory contrast","falsifier":"what would settle this on new games"}.')
    (model/'prompt.txt').write_text(prompt)

def fit():
    j=json.loads(source.read_text()); discovery=changed(j,'other_windows'); check=changed(j,'first_examples')
    response=json.loads((model/'client.json').read_text()); assert not response.get('is_error')
    raw=response['result']; prop=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
    assert set(prop['evidence']).issubset({example(r)[0] for r in discovery})
    assert prop['feature'] in ('distance','n_lower_routes','abstain')
    if prop['feature']!='abstain':assert prop['op'] in ('le','ge')
    families=[(prop['feature'],prop['op'])] if prop['feature']!='abstain' else [(key,op) for key in ('distance','n_lower_routes') for op in ('le','ge')]
    results=[]
    for feature,op in families:
        best=None
        for cut in sorted({x[feature] for x in discovery}):
            def pick(rows):
                return [x for x in rows if (x[feature]<=cut if op=='le' else x[feature]>=cut)]
            train=pick(discovery);hold=pick(check)
            score=(sum(x['delta'] for x in train),-len(train))
            item={'feature':feature,'op':op,'threshold':cut,'train_opportunities':len(train),'dev_first_opportunities':len(hold),'dev_gained':sum(x['delta']==1 for x in hold),'dev_lost':sum(x['delta']==-1 for x in hold),'dev_first_ids':[example(x)[0] for x in hold]}
            if best is None or score>best[0]:best=(score,item)
        results.append(best[1])
    favorable = any(f['dev_gained'] > f['dev_lost'] for f in results)
    selected = 'candidate_for_independent_confirmation' if favorable and prop['feature']!='abstain' else 'incumbent_immediate'
    reason = 'A strict paired win gain was reproduced on development.' if favorable else 'The development cohort did not reproduce a positive paired win difference.'
    save(directory/'result.json',dict(discovery_pairs=len(discovery),discovery_delta=[r['delta'] for r in discovery],development_scenes=j['cohorts'],changed_direction_first_opportunities=len(check),dev_first_delta=[r['delta'] for r in check],fits=results,selected=selected,reason=reason,glm=prop,usage=response['usage'],source_hash=digest(source)))
    print(len(discovery),len(check),results)
if __name__=='__main__':{'prepare':prepare,'fit':fit}[sys.argv[1]]()
