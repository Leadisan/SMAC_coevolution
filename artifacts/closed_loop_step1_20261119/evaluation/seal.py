"""Audit actual scene partition, frozen checkpoint dependencies, and release order."""
from datetime import datetime
from prepare import HERE,STUDY,ROOT,SPLITS,SEEDS,arms,read,sha,write
from evaluate import trial,policy_path

def main():
    rec=STUDY/'model/deploy/frozen.json'
    assert read(rec)['status']=='frozen'
    all_games={}
    dates={}
    manifests=[]
    for split,(_,n) in SPLITS.items():
        cases=read(HERE/f'{split}_manifest.json')['episodes']
        manifests.append(cases)
        audit=read(HERE/f'{split}_audit.json')
        all_games[split]=audit['native_games']
        assert all_games[split]==n*len(arms())
        stamps=[]
        for arm in arms():
            for s in range(1,n+1):
                base=trial(split,arm,s)
                attempts=read(base/'completed.json')
                task=base/f"attempt-{attempts['attempt']}"
                exit=read(task/'exit.json')
                result=read(task/'result.json')
                if arm!='rule':
                    _,kind,num=arm.split('_')
                    hp=sha(policy_path(kind,int(num)))
                    assert hp==result['policy_sha256']==read(HERE/f'checkpoints_{kind}.json')[num]
                    if kind in ('control','revised'):
                        assert hp==read(STUDY/'learning'/kind/f'seed-{num}'/'summary.json')['final_head_sha256']
                stamps.append([datetime.fromisoformat(exit[t]).timestamp() for t in ('started_utc','finished_utc')])
        dates[split]=[min(x[0] for x in stamps),max(x[1] for x in stamps)]
    assert dates['development'][1]<=rec.stat().st_mtime<=dates['fresh'][0]
    train=[e for s in SEEDS for e in read(STUDY/'learning'/f'manifest-{s}.json')['episodes']]
    history=[e for name,h in read(HERE/'historical_manifests.json').items() for e in read(ROOT/name)['episodes']]
    for k in ('sc2_seed','sha256'):
        evaluation_sets=[{e[k] for e in m} for m in manifests]
        train_set={e[k] for e in train}
        past_set={e[k] for e in history}
        assert len(train)==len(train_set)
        assert evaluation_sets[0].isdisjoint(evaluation_sets[1])
        assert all(train_set.isdisjoint(s) and past_set.isdisjoint(s) for s in evaluation_sets)
        assert train_set.isdisjoint(past_set)
    write(HERE/'seal_audit.json',dict(status='complete',scored_games=all_games,replays=sum(all_games.values()),training_scenarios=len(train),historical_manifests=len(read(HERE/'historical_manifests.json')),
        historic_unique=len({e['sc2_seed'] for e in history}),released_after_verified_upper_freeze=True,upper_freeze_sha256=sha(rec),actual_split_disjoint=True,
        audit_inputs={name:sha(HERE/name) for name in ('development_audit.json','fresh_audit.json','development_cards.json','fresh_cards.json','fresh_paired.json','execution_freeze.json')},
        starts_and_finishes_unix=dates,upper_freeze_unix=rec.stat().st_mtime))
if __name__=='__main__':main()
