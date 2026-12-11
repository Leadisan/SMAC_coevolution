"""Reconcile fixed whole-policy games and export development feedback by paired scene."""
from collections import Counter
from itertools import combinations
import math
from pathlib import Path
import sys

from course import HERE, COUNT, read, sha, write, guard
from collect import label


def verified(scene, arm):
    folder=HERE/'games'/f'{scene:03d}'/arm
    rec=read(folder/'receipt.json');rows=read(folder/'trace.json.gz');epi=rec['episode']
    assert rec['arm']==arm and rec['scene']==scene and rec['freeze_sha256']==sha(HERE/'freeze.json')
    assert sha(folder/'trace.json.gz')==rec['trace_sha256']
    assert sha(folder/'episode.SC2Replay')==epi['replay_sha256']==rec['archive']['replay_sha256']
    assert epi['complete'] and epi['steps']==len(rows) and rows[-1]['terminated']
    assert rec['deferred_steps']==[r['step'] for r in rows if r['timing_deferred']]
    return folder,rec,rows


def paired(scene,arm,base,alt):
    bfolder,br,left=base; afolder,ar,right=alt
    assert br['episode']['initial_state_sha256']==ar['episode']['initial_state_sha256']
    assert br['episode']['scenario_sha256']==ar['episode']['scenario_sha256']
    assert br['episode']['sc2_seed']==ar['episode']['sc2_seed']
    changes=ar['deferred_steps'];first=changes[0] if changes else None
    firstdiff=next((a['step'] for a,b in zip(left,right) if a['actions']!=b['actions']),None)
    for j in range(first-1 if first else len(left)):
        b,a=left[j],right[j]
        assert a['actions']==b['actions'] and a['timing_state_before']==b['timing_state_before']
        assert a['timing_state_after']==b['timing_state_after'] and a['masks']==b['masks']
    if first:
        b,a=left[first-1],right[first-1]; pair=a['timing_offer'];o,v=pair
        assert a['timing_state_before']==b['timing_state_before'] and a['masks']==b['masks']
        assert a['timing_offer']==b['timing_offer'] and a['timing_features']==b['timing_features']
        assert b['started'] and a['actions']==b['base_actions']==a['base_actions']
        assert all(a['actions'][i]==b['actions'][i] for i in range(5) if i!=o)
        local={'pair':pair,'features':a['timing_features'],'state_before':a['timing_state_before'],
               'owner_tag':a['public_before']['units'][o]['tag'],'target_tag':a['public_before']['visible'][f'e{v}'],
               'P0':label(left,br,bfolder,first,o,v),'candidate':label(right,ar,afolder,first,o,v)}
    else:
        local=None
    if firstdiff is None:
        assert len(left)==len(right) and br['episode']['outcome']==ar['episode']['outcome']
    else:
        assert first is not None and firstdiff>=first
    statuses=[]
    for t in changes:
        row=right[t-1];later=right[t] if t<len(right) else row
        check=later['timing_recheck']
        assert check['source_step']==t and check['pair']==row['timing_offer']
        assert row['actions']==row['base_actions'] and not row['started']
        statuses.append(check['status'])
    win=lambda r:int(r['episode']['outcome']=='win')
    return dict(id=f"{ar['episode']['sc2_seed']}:{arm}",scene=scene,arm=arm,seed=ar['episode']['sc2_seed'],
        choices=ar['choices'],deferred_steps=changes,first_deferred=first,first_different_joint_step=firstdiff,
        rechecks=dict(Counter(statuses)),immediate_outcome=br['episode']['outcome'],candidate_outcome=ar['episode']['outcome'],
        win_delta=win(ar)-win(br),first_window=local,baseline_replay=str((bfolder/'episode.SC2Replay').relative_to(HERE)),
        candidate_replay=str((afolder/'episode.SC2Replay').relative_to(HERE)))


def exact_p(net):
    g,l=net[1],net[-1];tot=g+l
    return sum(math.comb(tot,j) for j in range(g,tot+1))/2**tot if tot else 1.


def brief(p):
    local=p['first_window']
    out={k:p[k] for k in ('id','scene','win_delta','immediate_outcome','candidate_outcome','first_deferred','first_different_joint_step')}
    out['deferrals']=len(p['deferred_steps']);out['first_window']=None
    if local:
        out['first_window']={k:local[k] for k in ('pair','features')}
        for k in ('P0','candidate'):
            out['first_window'][k]={f:local[k][f] for f in ('actor_action','hp0','hp4','attack_reset_steps','recheck')}
    return out


def run(limit):
    guard();plans=read(HERE/'plans.json');arms=list(plans);nonbase=[a for a in arms if a!='P0']
    rows=[];outcomes={arm:[] for arm in arms}; base_choices=0; base_fired=0
    for i in range(1,limit+1):
        base=verified(i,'P0');base_choices+=base[1]['choices'];base_fired+=bool(base[1]['choices'])
        assert not base[1]['deferred_steps']
        outcomes['P0'].append(base[1]['episode']['outcome'])
        for arm in nonbase:
            other=verified(i,arm)
            outcomes[arm].append(other[1]['episode']['outcome'])
            rows.append(paired(i,arm,base,other))
    byarm={}; pairwise={};examples={}
    for arm in nonbase:
        sub=[a for a in rows if a['arm']==arm];c=Counter(a['win_delta'] for a in sub);checks=Counter()
        for s in sub:checks.update(s['rechecks'])
        byarm[arm]=dict(wins=sum(o=='win' for o in outcomes[arm]),gains=c[1],losses=c[-1],same=c[0],
            net=c[1]-c[-1],unadjusted_one_sided_exact_p=exact_p(c),legal_calls=sum(a['choices'] for a in sub),
            no_gate_choice_scenes=sum(a['choices']==0 for a in sub),triggers=sum(len(a['deferred_steps']) for a in sub),
            triggered_scenes=sum(bool(a['deferred_steps']) for a in sub),
            distinct_action_scenes=sum(a['first_different_joint_step'] is not None for a in sub),recheck_counts=dict(checks))
        examples[arm]={str(d):[brief(a) for a in sorted((p for p in sub if p['win_delta']==d and p['first_deferred'] is not None),
            key=lambda a:(len(a['deferred_steps']),a['scene']))[:2]] for d in (-1,0,1)}
    for a,b in combinations(arms,2):
        cs=Counter(int(v=='win')-int(u=='win') for u,v in zip(outcomes[a],outcomes[b]))
        pairwise[f'{b} minus {a}']={'gain':cs[1],'loss':cs[-1],'same':cs[0]}
    summary=dict(scenes=limit,native_games=limit*len(arms),master_seed=89560000,library='K1, frozen seed-172',
        baseline_wins=outcomes['P0'].count('win'),baseline_eligible_decisions=base_choices,baseline_scenes_with_eligible_choice=base_fired,
        plans=plans,vs_P0=byarm,outcomes={a:dict(Counter(v)) for a,v in outcomes.items()},all_paired_contrasts=pairwise,
        evidence='Whole-game development only. First-decision windows describe where divergence starts; later applications can contribute to the same terminal result.',
        freeze_sha256=sha(HERE/'freeze.json'),manifest_sha256=sha(HERE/'manifest.json'))
    target=HERE if limit==COUNT else HERE/f'interim-{limit}'
    write(target/'scene_pairs.jsonl',rows,lines=True);write(target/'brief_examples.json',examples);write(target/'summary.json',summary)
    print({a:(v['wins'],v['gains'],v['losses'],v['triggered_scenes'],v['triggers']) for a,v in byarm.items()},
        'P0=',summary['baseline_wins'],flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else COUNT)
