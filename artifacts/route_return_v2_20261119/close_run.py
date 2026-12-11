"""Cross-check the historical witnesses, frozen policies and completed native runs."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = HERE / 'evaluation'
def read(path):
    return json.loads(path.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def close():
    files = read(HERE/'study_freeze.json')['files']
    assert all(sha(HERE/k)==v for k,v in files.items())
    contract=read(HERE/'model/contract.json')
    assert contract['decision']=='train' and contract['witness_verified']
    for phase, fields in contract['provenance'].items():
        for k,v in fields.items():
            assert sha(HERE/'model'/phase/k)==v
    learned = read(HERE/'learning/protocol.json')
    assert learned['weights']['revised']==contract['joint_weight'] and learned['loss_weight']==contract['loss_multiplier']
    assert learned['weights']['control']==0 and all(sha(ROOT/k)==h for k,h in learned['source_sha256'].items())
    models = read(EVAL/'final_models.json')
    checkpoint_index={}
    summary_counts={}
    for arm in ('control','revised'):
        summary_counts[arm]={}
        for seed in (171,172,173):
            subdir=HERE/'learning'/arm/f'seed-{seed}'
            ckpt=subdir/'policy.json'
            assert sha(ckpt)==models['policy_hashes'][f'{arm}_{seed}']
            assert read(ckpt)['version']==8
            raw=read(subdir/'summary.json')
            assert raw['status']=='complete' and raw['environment_steps']==4096 and raw['n_updates']==8
            summary_counts[arm][seed]=dict(environment_steps=raw['environment_steps'],episodes=raw['episodes'],completed=raw['completed_episodes'])
            checkpoint_index[f'{arm}_{seed}']={'path':str(ckpt.relative_to(HERE)), 'sha256':sha(ckpt)}
    train=read(HERE/'learning/training_audit.json')
    assert train['total_native_steps']==24576 and train['status']=='complete'
    costly_retry=read(HERE/'learning/attempts/retry_receipt.json')['discarded_revised_172']['verified_replays']
    assert sum(s['steps'] for s in costly_retry)==430
    assert read(EVAL/'integrity.json')['verified_games']=={'development':72,'fresh':432}
    release=read(EVAL/'fresh_release.json')
    assert all(sha(EVAL/k)==h for k,h in release['receipts'].items())
    assert models['utc']<=release['utc'] and read(EVAL/'selected_rule.json')['utc']<=release['utc']
    outcomes={}
    for split,n in [('development',8),('fresh',48)]:
        manifest=read(EVAL/f'{split}_manifest.json')
        stats=read(EVAL/f'{split}_results.json')
        assert len(manifest['episodes'])==n==stats['scenes']
        receipts=list((EVAL/'games'/split).glob('*/*/completed.json'))
        assert len(receipts)==9*n==stats['games']
        for path in receipts:
            receipt=read(path); attempt=path.parent/f"attempt-{receipt['attempt']}"; exit_info=read(attempt/'exit.json')
            assert exit_info['code']==0 and sha(attempt/'result.json')==receipt['result_sha256']
            assert split!='fresh' or exit_info['started']>=release['utc']
        outcomes[split]=dict(scenes=n,paired_games=len(receipts),summary_sha256=sha(EVAL/f'{split}_results.json'))
    evidence_receipts=read(HERE/'evidence/receipts.json')
    assert len(evidence_receipts)==37 and all(sha(HERE/'evidence'/k/'result.json')==h for k,h in evidence_receipts.items())
    links=['PROTOCOL.md','study_freeze.json','evidence/controlled.json','evidence/brief_controlled.json','evidence/ANCHOR_POLICY.md','evidence/anchor_policy.json','model/contract.json','learning/training_audit.json','evaluation/selected_rule.json','evaluation/REPORT.md','evaluation/integrity.json','evaluation/fresh_results.json','evaluation/fresh_subgroups.json','learning/attempts/retry_receipt.json','model/fresh_prediction.json']
    assert all((HERE/k).is_file() for k in links)
    report=dict(timestamp=datetime.now(timezone.utc).isoformat(), status='complete', development_controlled_replays=len(evidence_receipts), official_glm_calls=len(contract['provenance']), glm_usage=contract['usage'],
                training=summary_counts,training_replay_audit_sha256=sha(HERE/'learning/training_audit.json'),checkpoints=checkpoint_index, splits=outcomes, fresh_released=release['utc'], selected_reference=read(EVAL/'selected_rule.json')['selected'],
                local_verified=read(EVAL/'fresh_results.json')['local_competence'],admission=read(EVAL/'fresh_results.json')['admission'],files={k:sha(HERE/k) for k in links})
    with (HERE/'closure.json').open('x') as stream:
        json.dump(report,stream,indent=2,ensure_ascii=False);stream.write('\n')
    print(report['status'],outcomes,report['admission'])

if __name__=='__main__':close()
