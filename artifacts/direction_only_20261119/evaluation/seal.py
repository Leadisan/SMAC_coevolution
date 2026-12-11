"""Certify independent split release, native exits, scenario separation and immutability."""
from collections import Counter
from datetime import datetime
import sys
from layout import BASELINES, HERE, LEARN, ROOT, arms, checkpoint, game_path, read, run, scene_manifest, sha, write, now
from overlap import checked


def dt(t):return datetime.fromisoformat(t)

def seal(r,split):
    r=int(r); assert split.startswith('fresh_'); where=run(r)
    certificate=read(HERE/'releases'/f'{split}.json'); model=read(where/'models.json'); protocol=read(HERE/'protocol.json'); development=read(where/'development_results.json'); independent=read(where/f'{split}_results.json')
    assert certificate['round']==r and certificate['models']==sha(where/'models.json') and certificate['development']==sha(where/'development_results.json') and certificate['baselines']==sha(HERE/'baseline_lock.json')
    assert dt(model['utc'])<=dt(development['utc'])<=dt(certificate['utc'])<=dt(independent['utc'])
    assert all(sha(checkpoint(r,a))==h for a,h in model['policies'].items())
    assert sha(ROOT/model['contract'])==model['contract_sha']
    for k,digest in model.get('archived_source_hashes',{}).items():assert sha(where/'frozen_sources'/k)==digest
    dependency_receipts={}
    if r==2:
        train_freeze=read(LEARN/'round_002/freeze.json'); frozen=where/'frozen_sources'/LEARN.relative_to(ROOT)/'reachable_pair.py'
        trained_digest=train_freeze['sources']['learning/reachable_pair.py']
        assert trained_digest==sha(frozen)==model['archived_source_hashes'][str((LEARN/'reachable_pair.py').relative_to(ROOT))]
        dependency_receipts['reachable_pair.py']=dict(sha256=trained_digest,training_freeze=sha(LEARN/'round_002/freeze.json'),archive_sha256=sha(frozen),live_sha256=sha(LEARN/'reachable_pair.py'))
    independent_files=checked(); scene_count=read(scene_manifest(split))['episodes']; assert len(scene_count)==300
    initial_states=Counter(); complete=Counter(); failed=Counter(); earliest=None; latest=None
    for scene,e in enumerate(scene_count,1):
        start=set()
        for a in arms(split):
            loc=game_path(r,split,a,scene);valid=read(loc/'completed.json');p=loc/f"attempt-{valid['attempt']}";x=read(p/'exit.json');q=read(p/'result.json');ep=q['episode'];assert x['code']==0 and dt(x['started'])>=dt(certificate['utc'])
            assert ep['complete'] and ep['scenario_sha256']==e['sha256'] and ep['sc2_seed']==e['sc2_seed']
            assert q['manifest_sha256']==certificate['manifest'] and sha(p/'result.json')==valid['result_sha256']; assert q['archive']['replay_sha256']==sha(p/'episode.SC2Replay')
            start.add(ep['initial_state_sha256']);complete[a]+=1
            failed[a]+=sum(read(f)['code']!=0 for f in loc.glob('attempt-*/exit.json'))
            t=dt(x['started']);end=dt(x['finished']);earliest=min(t,earliest) if earliest else t;latest=max(end,latest) if latest else end
        assert len(start)==1;initial_states.update(start)
    assert len(initial_states)==len(scene_count) and sum(complete.values())==independent['games']==1500
    assert abs(independent['uncertainty']['alpha']-certificate['alpha'])<1e-14
    write(where/f'{split}_seal.json',dict(utc=now(),round=r,split=split,sources_and_policy_validated=True,declared_alpha=certificate['alpha'],additional_dependency_verification=dependency_receipts,independent_training_and_evaluation_manifests=independent_files,initial_states=len(initial_states),complete=complete,failed_attempts=failed,first_start=earliest.isoformat(),last_end=latest.isoformat(),release=certificate['utc'],models_sha=sha(where/'models.json'),contract_sha=model['contract_sha'],results_sha=sha(where/f'{split}_results.json'),raw_sha=sha(where/f'{split}_raw.json'),report_sha=sha(where/f'{split}_REPORT.md'),local=independent['local'],admit=independent['admit']))
    print('sealed',dict(complete),'failed attempts',dict(failed))

if __name__=='__main__':seal(*sys.argv[1:])
