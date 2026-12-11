"""Check the executed scene and checkpoint splits, timestamps, and native completion receipts."""
from prepare import HERE, ROOT, SEEDS, read, sha, write
from evaluate import arms, trial_dir


def audit():
    study=HERE.parent
    seal=study/'model/deploy/frozen.json'
    assert read(seal)['status']=='frozen'
    history=read(HERE/'historical_supplement.json')
    assert history['evaluation_overlap']=={'sha256':0,'sc2_seed':0}
    train=[e for seed in SEEDS for e in read(study/'learning'/f'manifest-{seed}.json')['episodes']]
    splits={name:read(HERE/f'{name}_manifest.json')['episodes'] for name in ('development','fresh')}
    snapshots={}
    for kind in ('control','revised'):
        expected=read(HERE/f'checkpoints_{kind}.json')
        for seed in SEEDS:
            d=study/f'learning/{kind}/seed-{seed}'
            report=read(d/'summary.json')
            final=report['final_head_sha256']
            assert report['status']=='complete' and final==expected[str(seed)]==sha(d/'policy.json')==sha(d/'checkpoints/v8.json')
            snapshots[f'{kind}-{seed}']=final
    all_slices=[train,*splits.values()]
    for key in ('sha256','sc2_seed'):
        parts=[{e[key] for e in group} for group in all_slices]
        assert all(len(part)==len(group) for part,group in zip(parts,all_slices))
        assert len(set.union(*parts))==sum(map(len,parts))
    dev_done=[trial_dir('development',a,i)/'completed.json' for a in arms() for i in range(1,len(splits['development'])+1)]
    fresh_attempts=[p for a in arms() for i in range(1,len(splits['fresh'])+1) for p in trial_dir('fresh',a,i).glob('attempt-*/process.log')]
    fresh_starts=[p.stat().st_mtime_ns for p in fresh_attempts]
    # Attempt directories update as files are added. File birth time is optional on Linux;
    # first command is launched only after receipt in evaluate.py, independently hash-verified per split.
    assert max(p.stat().st_mtime_ns for p in dev_done) <= seal.stat().st_mtime_ns <= min(fresh_starts)
    all_report={k:read(HERE/f'{k}_audit.json') for k in splits}
    assert sum(r['games'] for r in all_report.values())==360
    write(HERE/'seal_audit.json',dict(status='complete',arm_count=len(arms()),fixed_head_sha256=snapshots,
       held_out_receipt_sha256=sha(seal),last_dev_completion_mtime_ns=max(p.stat().st_mtime_ns for p in dev_done),
       prior_manifests=history['all_manifest_files'],unique_historical_scenarios=history['historical_distinct_values']['sha256'],
       unmatched_scenario_hashes_or_sc2_seeds=0,training_allocated_scenarios=len(train),split_counts={n:len(s) for n,s in splits.items()},
       fresh_receipt_mtime_ns=seal.stat().st_mtime_ns,first_fresh_process_log_mtime_ns=min(fresh_starts),
       audit_sha256={n:sha(HERE/f'{n}_audit.json') for n in splits},native_replay_files_audited=sum(r['native_replays_checked'] for r in all_report.values())))


if __name__=='__main__':
    audit()
