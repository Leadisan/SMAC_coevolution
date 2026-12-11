"""Development-only observation coverage preview, never a counterfactual rollout."""
import copy
import json
from pathlib import Path
from unittest.mock import patch
from skill_evolution.coverage_followup import runtime as r
from skill_evolution import pilot as p
from skill_evolution.round2 import audit as core

ROOT = p.ROOT
PRESET = {'max_steps':4,'combat_params':{'window_fire':True,'range_preserving_move':True,'target_scoring':True}}


def advance(manager,payload):
    if not manager.active:manager.select('adaptive_focus_fire',posture='balanced')
    actions,telemetry=manager.step(payload,5);manager.commit_final_actions(actions)
    return actions,telemetry


def inspect(path):
    observations={};actions={}
    for line in path.open():
        e=json.loads(line)
        if e['event']=='skill_observation':observations.setdefault(e['episode'],[]).append(e['payload'])
        if e['event']=='skill_step':actions[(e['episode'],e['step'])]=e['h1_timing']['selected_actions']
    rows=[]
    for ep,obs in observations.items():
        base=r.old.BASE(**PRESET);anchors={};verified=0
        for step,payload in enumerate(obs):
            def allocate(state,n,**kwargs):
                baseline=r.old.ALLOCATOR(state,n,**kwargs)
                for mode,proposal in [('legacy',r.ORIGINAL_PROPOSE('shot_commit',state,baseline,kwargs)),
                                      ('broad',r.broad_proposal(state,baseline,kwargs)),
                                      ('alternative',r.alternative_proposal(state,baseline,kwargs))]:
                    if mode not in anchors and proposal['eligible']:
                        actor=proposal['plan']['controlled_units'][0];target=proposal['plan']['targets'][actor]
                        anchors[mode]={'step':step,'actor':actor,'target':target,
                            'features':r.old.local_features(payload,actor,target)}
                return baseline
            with patch.object(r.old.MODULE,'allocate_adaptive_focus_fire',allocate):
                actual,_=advance(base,payload)
            assert actual==actions[(ep,step)],'BASE replay mismatch'
            verified+=1
        for mode,a in anchors.items():
            a['base_path_future']={}
            for lag in (0,1,2,3,4):
                step=a['step']+lag
                state=obs[step]['state'] if step<len(obs) else None
                legal=bool(state and state['allies'].get(a['actor'],{}).get('alive') and r.ex._native_legal(state,a['actor'],a['target']))
                a['base_path_future'][str(lag)]={'physical_available':legal,
                    'attack_differs_from_base':legal and actions[(ep,step)][int(a['actor'][1:])]!=6+int(a['target'][1:])}
        rows.append({'episode':ep,'verified_base_steps':verified,'anchors':anchors})
    summary={}
    for mode in r.MODES:
        present=[g['anchors'][mode] for g in rows if mode in g['anchors']]
        summary[mode]={'anchors':len(present),'lags':{str(lag):{
            key:sum(a['base_path_future'][str(lag)][key] for a in present)
            for key in ('physical_available','attack_differs_from_base')} for lag in (0,1,2,3,4)}}
    return {'scope':'Only prior H1 development BASE observations; no outcomes or holdout; future availability on BASE path is diagnostic, not intervention evidence.',
        'source':str(path),'source_sha256':p.sha(path),'rows':rows,'summary':summary}

if __name__=='__main__':
    data=inspect(ROOT/'artifacts/research_sequence_v1_20261109/h1/development/skip/events.jsonl')
    output=ROOT/'artifacts/coverage_followup_v1_20261109/preflight_alternative.json'
    assert not output.exists();p.write(output,data)
    print(json.dumps(data['summary'],indent=2))
