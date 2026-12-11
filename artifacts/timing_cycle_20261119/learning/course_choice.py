"""Choose a timing family from whole-game development data after paired-trajectory feedback."""
import json
import sys
from pathlib import Path
from learn import CYCLE,digest,save

course=CYCLE/'data/policy_dev'
learn=CYCLE/'learning/round_003'
model=CYCLE/'model/r003'


def prepare():
    course_stats=json.loads((course/'summary.json').read_text())
    assert course_stats['scenes']==64
    plans=json.loads((course/'plans.json').read_text())
    rows=[json.loads(line) for line in (course/'scene_pairs.jsonl').read_text().splitlines()]
    score={}
    ex=[]
    for arm in plans:
        if arm=='P0':continue
        rs=[r for r in rows if r['arm']==arm]
        score[arm]=[sum(r['win_delta']==v for r in rs) for v in (1,-1,0)]
        for d in (-1,0,1):
            choices=sorted((r for r in rs if r['win_delta']==d and r['first_window']),key=lambda r:len(r['deferred_steps']))
            if not choices:continue
            r=choices[0]; w=r['first_window']
            ex.append([r['id'],r['first_deferred'],len(r['deferred_steps']),w['features']['target_distance'],w['features']['ally_ready_on_target'],w['features']['n_lower_routes'],w['P0']['actor_action'],w['candidate']['actor_action'],r['immediate_outcome'],r['candidate_outcome']])
    audit=json.loads((CYCLE/'runtime/first-call/r002/summary.json').read_text())
    assert len(rows)==256
    if not learn.exists():learn.mkdir()
    if not model.exists():model.mkdir()
    save(learn/'development_choices.json',{'schedules':plans,'gains_losses_equal':score,'examples':ex})
    prompt=('Review and choose the upper-level timing implementation for our SC2 controller. Only development game results below. P0 calls now. Every deferral executes all 5 original orders for one decision then rebinds using the same game observations; the next eligible check cannot defer again. K1 is the frozen direction model. In round 2, fitting isolated single interventions widened the GLM distance interval [3.3,4.3] to [1.15,4.89]. In 64 full development games this won 4/lost 3 vs P0; delay-only-first changed the win indicator just as the complete policy in 4 of those 7 flip games. A full policy must be learned using repeated calls and whole wins. On the earlier 64 development games, the baseline gave K0 and K1 different commands in 28 games and a different win indicator in 5. Under the repeated wide distance gate they differed in 22 games but never in the win indicator. In one dev case deferral removed the direction competition entirely, in another the libraries still chose different directions and both won. Consider whether to leave meaningful direction choices to K1. Among 478 one-shot prefixes in separate dev games, 19 reranked a still-eligible pair, one changed winner versus keeping its original target. Do not mix this with timing at fixed binding.\n'
      +'New curriculum: 64 new matched development games per predeclared alternative. One new K1 training arm each for ally_ready (at least one teammate with legal bound target attack and remaining cooldown<=8), no_lower (no proven safer legal move), glm_distance (narrow distance band), fit_distance (prior wide band). Gains/losses/ties vs P0: '+json.dumps(score,separators=(',',':'))+'\n'
      +'Paired trajectories [seed:arm,first delay step,number of delays,distance,teammates ready,number of safer routes,first P0 and delayed owner order,whole P0 and delayed outcomes]. Order IDs 1 stop,2..5 move,6+ enemy index attack. Later repeated delays can affect outcomes. '+json.dumps(ex,separators=(',',':'))+'\n'
      +'Your task: choose ONE falsifiable condition family from {distance, ally_ready, no_lower}, preferring an empirical benefit robust to repeated calls; if no single family has defensible evidence, choose P0. For distance, local training selects between the two frozen widths using full-game net wins (prefer the narrow one on a tie). For ally_ready or no_lower test the specified threshold. Use exact case ids. Return only JSON {"family":"distance/ally_ready/no_lower/P0","evidence":["seed:arm","seed:arm"],"mechanism":"one sentence contrasting decisive GAMES","falsifier":"one full-game comparison"}. State uncertainty; future outcomes are forbidden inputs. Under 100 words.')
    (model/'prompt.txt').write_text(prompt)
    print('chars',len(prompt),'score',score)


def fit():
    j=json.loads((model/'client.json').read_text());assert not j.get('is_error')
    raw=j['result'];p=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
    d=json.loads((learn/'development_choices.json').read_text());scores=d['gains_losses_equal']
    exids={r[0] for r in d['examples']};assert set(p['evidence']).issubset(exids)
    if p['family']=='distance':
        name=max(['glm_distance','fit_distance'],key=lambda k:scores[k][0]-scores[k][1])
    else:
        name=p['family'];assert name in ('P0','no_lower','ally_ready')
    save(learn/'proposal.json',p)
    save(learn/'fit.json',dict(selected=name,curriculum_scores=scores,usage=j['usage']))
    paths=[course/'freeze.json',course/'summary.json',course/'scene_pairs.jsonl',learn/'development_choices.json',learn/'fit.json',learn/'proposal.json',model/'client.json',model/'prompt.txt',Path(__file__).resolve()]
    save(learn/'policy.json',dict(clauses=d['schedules'][name],family=p['mechanism'],provenance={str(v.relative_to(CYCLE)):digest(v) for v in paths}))
    print('trained upper timing',name,d['schedules'][name])

if __name__=='__main__':
    {'prepare':prepare,'fit':fit}[sys.argv[1]]()
