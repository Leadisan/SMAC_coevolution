"""Compare zero, one or repeated deferrals in whole paired development games."""
from pathlib import Path
import json
import sys
from learn import CYCLE, digest, save

model=CYCLE/'model/r004'
study=CYCLE/'runtime/first-full'
out=CYCLE/'learning/round_004'
def prepare():
    model.mkdir(exist_ok=True);out.mkdir(exist_ok=True)
    evidence={};examples=[]
    for cohort in ('scheduler','course'):
        rows=json.loads((study/cohort/'scene_detail.json').read_text())
        for n,band in [(2,'wide'),(3,'narrow')]:
            sub=[r for r in rows if r['plan']==n]
            assert len(sub)==64
            counts={k:[sum((r[k]=='win')>(r['p0']=='win') for r in sub),sum((r[k]=='win')<(r['p0']=='win') for r in sub)] for k in ('one','repeated')}
            evidence[cohort+'_'+band]=counts
            if n==3:
                for v in (1,-1,0):
                    choices=[r for r in sub if r['win_delta_repeated_vs_first']==v and len(r['repeat_steps'])>1]
                    if choices:
                        r=choices[0];examples.append([r['seed'],r['repeat_steps'][:6],r['p0'],r['one'],r['repeated'],r['first_joint_difference_repeated_vs_one']])
    save(out/'development.json',dict(paired=evidence,examples=examples))
    prompt=('SC2 controller, upper timing only. On the next eligible decision after a postponement we still let the rule recheck and start normally. The question is whether to remember an earlier deferral and suppress later deferrals in the same episode. We natively compared the first qualifying delay only vs all qualifying delays on ALL 128 development scenes, not just scenes with win flips. Exclude confirmation outputs. Two disjoint cohorts of 64, K1 frozen. COUNTS: [gained wins,lost wins] vs never delaying, not independent anchors. Wide distance=[1.15,4.89], narrow=[3.3,4.3]. '+json.dumps(evidence,separators=(',',':'))+'\nPaired examples [seed,first few repeated deferral steps,P0 outcome,once outcome,repeated outcome,first actual action divergence between once/repeated]. '+json.dumps(examples,separators=(',',':'))+'\nSupervisor: a second deferral can rescue some games and spoil others. Wide gate is unstable, and earlier points that looked locally healthy sometimes ultimately lost. Among two direction libraries under narrow timings we must check complete games and interaction. Verify signs and whether any healthy hypothesis remains. Return JSON {"band":"narrow, wide, or neither","frequency_family":"fit_once_vs_repeated or retain_P0","evidence":[integer game seed,integer game seed],"prediction":"one clear behavioral comparison, acknowledge counterexample","falsifier":"one disconfirming prospective whole-game comparison"}. For a defensible band, we fit frequency on development only by maximum worst-cohort net wins then total net wins with previous immediate plan available as a baseline; independently test only a genuinely new candidate. Be concise.')
    (model/'prompt.txt').write_text(prompt)

def fit():
    j=json.loads((model/'client.json').read_text());assert not j.get('is_error')
    raw=j['result'];p=json.loads(raw[raw.index('{'):raw.rindex('}')+1]);d=json.loads((out/'development.json').read_text())
    assert set(p['evidence']).issubset({e[0] for e in d['examples']})
    band=p['band']; options={'P0':(0,0)}; clauses=[]
    if p['frequency_family']=='fit_once_vs_repeated' and band in ('wide','narrow'):
        values={'narrow':(3.3,4.3),'wide':(1.15,4.89)}[band]
        for mode in ('one','repeated'):
            per_cohort=[row[mode] for key,row in d['paired'].items() if key.endswith('_'+band)]
            net=[gained-lost for gained,lost in per_cohort]
            options[mode]=(min(net),sum(net))
        choice=max(options,key=options.get)
        if choice!='P0':clauses=[{'feature':'target_distance','op':'ge','threshold':values[0]},{'feature':'target_distance','op':'le','threshold':values[1]}]
    else:
        assert p['frequency_family']=='retain_P0' or band=='neither';choice='P0'
    save(out/'proposal.json',p);save(out/'fit.json',{'selected':choice,'ranks':options,'usage':j['usage']})
    files=[study/'summary.json',study/'scheduler/scene_detail.json',study/'course/scene_detail.json',model/'prompt.txt',model/'client.json',out/'proposal.json',out/'development.json',out/'fit.json',Path(__file__).resolve()]
    save(out/'policy.json',dict(clauses=clauses,max_deferrals_per_game=1 if choice=='one' else None,family=p['prediction'],provenance={str(f.relative_to(CYCLE)):digest(f) for f in files}))
    print(band,choice,options)
if __name__=='__main__':{'prepare':prepare,'fit':fit}[sys.argv[1]]()
