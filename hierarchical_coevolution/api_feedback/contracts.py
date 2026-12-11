"""Compact initial/feedback contracts. No free-form code or hidden-state input."""
import math

CHOICES=('rule','g0','g1','g2')
WEIGHTS=('withdraw_distance_gain','cover_target_attack_choice','withdraw_health_loss')

def validate_initial(v):
    if not isinstance(v,dict) or set(v)!={'weights','option'}:raise ValueError('initial_fields')
    validate_option({'option':v['option']})
    if not isinstance(v['weights'],list) or len(v['weights'])!=3:raise ValueError('candidate_count')
    for w in v['weights']:
        if not isinstance(w,list) or len(w)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) or x not in (0,.01,.025,.05) for x in w) or sum(w)>.1000001:raise ValueError('invalid_weights')
    if len({tuple(w) for w in v['weights']})!=3:raise ValueError('duplicate_candidates')

def validate_option(v):
    if not isinstance(v,dict) or set(v)!={'option'} or v['option'] not in CHOICES:raise ValueError('invalid_option')

INITIAL=[{'role':'system','content':'Return only compact JSON. No tools. Proposals are hypotheses, never claimed improvements.'},
{'role':'user','content':'SMACv2 native protoss_5_vs_5. Fixed rule -> optional 8-step neural withdraw/cover -> rule. Lowest-HP ally withdraws, others cover a team-visible target. Once/battle, entry HP<=0.8; >=2 allies alive and attack available. Shared GRU actor: local obs, legal role/target messages, goal ID; global state critic-only. Option reward excludes later rule continuation. New policies are untrained. Propose 3 distinct shaping weight triples ordered [distance gain,legal cover attack submission,protected health loss penalty]. Each weight in [0,0.01,0.025,0.05], sum<=0.1. Geometry/attack are proxies, not damage. Each candidate and matched zero-shaping control gets 50k joint env steps, 3 training seeds. Choose initial deployment option rule/g0/g1/g2; goal IDs match triples. No training results yet. All choices will later be evaluated against the same final library; this initial choice is frozen before seeing results. Reply exactly {"weights":[[a,b,c],[d,e,f],[g,h,i]],"option":"rule or g0 or g1 or g2"}. Keep reasoning brief.'}]

def candidates(v):
    validate_initial(v)
    return [{'rationale':f'GLM-5.3 candidate g{i}; actual response in API ledger, not a human fallback.','weights':dict(zip(WEIGHTS,w))} for i,w in enumerate(v['weights'])]
