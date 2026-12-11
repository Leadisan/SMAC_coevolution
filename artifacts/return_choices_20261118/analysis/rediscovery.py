"""Named, visible exceptions reviewed only after original retained-rule confirmation finished."""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SPLITS=('discovery','validation')
OPTIONS={'live_rule_other_legal_attack':'switch','only_one_legal_attack':'wait'}
def matches(name,a):
    if name=='live_rule_other_legal_attack':
        return a['rule_action'] in a['legal_attacks'] and a['rule_action']!=6+a['target']
    if name=='only_one_legal_attack':return len(a['legal_attacks'])==1
    raise KeyError(name)

def rows(p):
    with gzip.open(p/'trajectory.jsonl.gz','rt') as f:return [json.loads(l) for l in f]

def digest(data):return hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()
def info(pair,anchor,label,sp,fold):
    own=anchor['owner'];target=anchor['target'];alt=anchor['alternate_action']
    def step_info(path):
        rs=rows(path)
        first=rs[anchor['step']-1]
        actions=first['actions']
        return dict(owner_action=actions[own], teammate_target={f'u{i}':f'e{a-6}' for i,a in enumerate(actions) if i!=own and a>=6},
            joint_action_digest=digest([r['actions'] for r in rs]),action_at_step=actions,option_end=first['option_end'])
    a=step_info(fold/'reference');b=step_info(fold/f"step-{anchor['step']:03}"/label)
    ref=pair['reference'];cand=pair['candidate']
    assert a['teammate_target']==b['teammate_target']
    return dict(id=f"{sp[0].upper()}{anchor['scene']}.{anchor['step']}.{label}",scene=anchor['scene'],step=anchor['step'],owner=own,old_target=target,
        alternative_action=alt,legal_attacks=anchor['legal_attacks'],rule_action=anchor['rule_action'],owner_hp=anchor['owner_hp_ratio'],owner_cd=anchor['owner_cd'],
        exposure=anchor['exposure'],bound_hp=anchor['bound_hp_ratio'],alternative_hp=anchor['alternate_hp_ratio'],teammate_target=a['teammate_target'],
        reference={**a,**{k:ref[k] for k in ('outcome','owner_hp_ratio_t4','bound_hp_ratio_t4','enemy_team_hp_ratio_t4','team_hp_ratio_t4','cooldown_reset_at_fork')}},
        alternative={**b,**{k:cand[k] for k in ('outcome','owner_hp_ratio_t4','bound_hp_ratio_t4','enemy_team_hp_ratio_t4','team_hp_ratio_t4','cooldown_reset_at_fork')}})
def stats(samples):
    locs=defaultdict(list); ws=Counter()
    for r in samples:
        diff=int(r['alternative']['outcome']=='win')-int(r['reference']['outcome']=='win')
        locs[r['id'].split('.')[0]].append(diff);ws[diff]+=1
    return dict(opportunities=len(samples),support_scenes=sorted(locs),wins_gained=ws[1],wins_lost=ws[-1],win_ties=ws[0],
        gain_scenes=sorted(s for s,v in locs.items() if mean(v)>0),loss_scenes=sorted(s for s,v in locs.items() if mean(v)<0),
        opposite_gains_and_losses_in_one_scene=sorted(s for s,v in locs.items() if min(v)<0<max(v)))
def main():
    samples={name:[] for name in OPTIONS}
    overlap=[]
    no_gain=[]
    for sp in SPLITS:
        nat=ROOT/'native'/sp
        anc={(r['scene'],r['step']):r for r in json.loads((nat/'anchors.json').read_text())}
        pairs=[json.loads(l) for l in (nat/'pairs.jsonl').read_text().splitlines()]
        hpairs={(p['scene'],p['step']):p for p in pairs if p['action']=='handoff'}
        for p in pairs:
            if not p['available']:continue
            s,t,action=p['scene'],p['step'],p['action']
            a=anc[s,t];folder=nat/f'scene-{s:03}'
            for opt,branch in OPTIONS.items():
                if action==branch and matches(opt,a):
                    q=info(p,a,action,sp,folder)
                    samples[opt].append(q)
                    if sp=='validation' and action=='switch' and q['reference']['outcome']!='win' and q['alternative']['outcome']=='win':
                        h=info(hpairs[s,t],a,'handoff',sp,folder)
                        eq=q['alternative']['joint_action_digest']==h['alternative']['joint_action_digest']
                        overlap.append(dict(id=q['id'],sibling=h['id'],same_full_joint_actions=eq,switch_digest=q['alternative']['joint_action_digest'],
                            handoff_digest=h['alternative']['joint_action_digest'],**{'teammate_target':q['teammate_target']}))
            if action=='switch' and not matches('live_rule_other_legal_attack',a) and p['reference']['outcome']!='win' and p['candidate']['outcome']=='win':
                no_gain.append(info(p,a,action,sp,folder))
    cards={}
    for name,rr in samples.items():
        g= [r for r in rr if r['reference']['outcome']!='win' and r['alternative']['outcome']=='win']
        l= [r for r in rr if r['reference']['outcome']=='win' and r['alternative']['outcome']!='win']
        t= [r for r in rr if (r['reference']['outcome']=='win')==(r['alternative']['outcome']=='win')]
        cards[name]=dict(full=stats(rr),by_split={'discovery':stats([r for r in rr if r['id'][0]=='D']),'validation':stats([r for r in rr if r['id'][0]=='V'])},
            gains=g,losses=l,tie_examples=[next((r for r in t if r['id'][0]==q),None) for q in ['D','V']])
    out=dict(former_decision='retain immediate',selection='two conditions proposed post hoc after both development cohorts; independent third cohort required',
             conditions=cards,overlapping_handoffs=overlap,switch_wins_excluded_by_predicate=no_gain)
    (HERE/'rediscovery.json').write_text(json.dumps(out,indent=2)+'\n')
    for name,c in cards.items(): print(name,c['full'],c['by_split'])
    print('overlap',overlap)
if __name__=='__main__':main()
