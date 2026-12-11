"""Check the native branch inventory and independently verify the sampled mutation at every step."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
from run import HERE,STUDY,ROOT,PRIOR,file_hash,read,folder,read_rows,BEFORE,CORE,verify,dump

def main(split):
    manifest=read(STUDY/'scenes'/f'{split}_manifest.json')
    anchors=read(HERE/split/'anchors.json')
    pairs=[json.loads(l) for l in (HERE/split/'pairs.jsonl').read_text().splitlines()]
    facts={(a['scene'],a['step']):a for a in anchors}
    assert len(facts)==len(anchors) and len(pairs)==3*len(anchors)
    refs={}; outcomes={}; branches=[]; games=0; total_steps=0; scopes=0
    for scene,sc in enumerate(manifest['episodes'],1):
        p=folder(split,scene)
        run=read(p/'result.json')
        assert run['source_sha256']==file_hash(HERE/'run.py')
        assert run['episode']['scenario_sha256']==sc['sha256'] and run['episode']['complete']
        assert run['trajectory_sha256']==file_hash(p/'trajectory.jsonl.gz') and run['archive']['replay_sha256']==file_hash(p/'episode.SC2Replay')
        refs[scene]=read_rows(p);outcomes[scene]=run['episode']['outcome']
        assert [r['step'] for r in refs[scene] if r['anchor']]==[a['step'] for a in anchors if a['scene']==scene]
        if split=='discovery':
            previous=read(PRIOR/'analysis/return_rule/development'/f'{scene:03}'/'result.json')
            assert previous['episode']['initial_state_sha256']==run['episode']['initial_state_sha256']
            assert previous['episode']['outcome']==outcomes[scene]
        games+=1;total_steps+=len(refs[scene])
    for pair in pairs:
        key=pair['scene'],pair['step']
        a=facts[key]; action=pair['action']
        ref=refs[a['scene']]
        if not pair['available']:
            assert action=='switch' and a['alternate_action'] is None and pair['candidate'] is None
            continue
        p=folder(split,a['scene'],action,a['step'])
        run=read(p/'result.json')
        assert run['source_sha256']==file_hash(HERE/'run.py')
        assert run['episode']['complete'] and run['replay_verified']
        assert run['trajectory_sha256']==file_hash(p/'trajectory.jsonl.gz') and run['archive']['replay_sha256']==file_hash(p/'episode.SC2Replay')
        assert run['episode']['initial_state_sha256']==read(folder(split,a['scene'])/'result.json')['episode']['initial_state_sha256']
        rows=read_rows(p)
        matched=len(rows)==len(ref)
        for r in rows:
            if r['step']<=len(ref) and r['actions']!=ref[r['step']-1]['actions']:
                matched=False
            if r['step']<a['step']:
                verify(r,ref[r['step']-1],tuple(set(CORE+BEFORE))+('native_outcome_after',))
            if r['step']==a['step']:
                verify(r,ref[r['step']-1],BEFORE)
                oi=a['owner']
                assert r['native_submissions'][oi]=='accepted'
                expected={'wait':1,'switch':a['alternate_action'],'handoff':a['rule_action']}[action]
                assert r['actions'][oi]==expected and r['masks'][oi][expected]==1
            for i,executed in enumerate(r['actions']):
                if r['owner']!=i:
                    assert executed==r['base_actions'][i]
            if r['step']<a['step'] or r['owner'] is None:
                continue
            if r['step']==a['step'] or (action=='handoff' and r['invocation']==a['invocation']):
                assert r['execution']==action
                if action=='handoff':
                    assert r['owner_action']==r['owner_rule_action']
                scopes+=1
            elif r['phase_eligible']:
                assert r['owner_action']==r['bound_target_action'] and r['execution']=='immediate'
            else:
                assert r['owner_action']==r['parent_owner_action'] and r['execution']=='walker'
        if matched:
            assert run['episode']['outcome']==outcomes[a['scene']]
        branches.append(dict(scene=a['scene'],step=a['step'],action=action,identical_first_joint_action=rows[a['step']-1]['actions']==ref[a['step']-1]['actions'],
                             identical_full_joint_trajectory=matched,outcome=run['episode']['outcome'],replay_sha256=run['archive']['replay_sha256']))
        games+=1; total_steps+=len(rows)
    source_files=[HERE/'run.py',HERE/'seal.py',PRIOR/'analysis/return_rule.py',PRIOR/'learning/phase_runtime.py',
                 ROOT/'artifacts/skill_training_20261118/learning/runtime.py',ROOT/'artifacts/skill_training_20261118/learning/policy.py',
                 ROOT/'artifacts/skill_training_20261118/learning/guided/seed-172/checkpoints/v8.json',
                 ROOT/'hierarchical_coevolution/runtime.py',ROOT/'SMAC_skills/skills/current/skill_manager.py',
                 ROOT/'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map']
    dump(HERE/split/'native_audit.json',dict(status='complete',split=split,games=games,decisions=total_steps,anchors=len(anchors),
          reference_scenes=len(refs),branch_games=len(branches),unavailable=len(pairs)-len(branches),alteration_steps=scopes,
          source_hashes={str(p.relative_to(ROOT)):file_hash(p) for p in source_files},
          manifest_sha256=file_hash(STUDY/'scenes'/f'{split}_manifest.json'),paired_index_sha256=file_hash(HERE/split/'pairs.jsonl'),
          anchors_sha256=file_hash(HERE/split/'anchors.json'),branch_receipts=branches))
    print(split,'native audit',games,total_steps,len(branches),len(anchors),flush=True)

if __name__=='__main__':
    main(sys.argv[1])
