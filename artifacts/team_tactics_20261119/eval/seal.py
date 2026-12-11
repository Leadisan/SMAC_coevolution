"""Seal the two held-out batches after the single selected policy finished."""
from collections import Counter
from datetime import datetime
import hashlib
from native import HERE, arm_path, home, manifest, read, sha, verify, write

def main():
    selected=read(HERE/'selected.json');arm=selected['arm']
    assert selected['arm_sha']==sha(arm_path(arm))
    decision=datetime.fromisoformat(selected['released_utc'])
    verify(read(arm_path(arm))['sources'])
    manifests={s:sha(manifest(s)) for s in ('dev','A','B')}; assert manifests==selected['manifests']
    receipts=hashlib.sha256();episodes=0;codes=Counter();earliest=None;latest=None
    for split in ('A','B'):
        for i in range(1,151):
            for name in ('incumbent',arm):
                folder=home(split,name,i);receipt=read(folder/'completion.json')
                successful=folder/str(receipt['attempt'])
                summary=successful/'result.json';assert sha(summary)==receipt['sha']
                for file in folder.glob('*/exit.json'):
                    codes[str(read(file)['code'])]+=1
                exit_status=read(successful/'exit.json');assert exit_status['code']==0
                if name==arm:
                    at=datetime.fromisoformat(exit_status['started']);end=datetime.fromisoformat(exit_status['finished'])
                    assert decision<=at
                    earliest=at if earliest is None else min(earliest,at);latest=end if latest is None else max(latest,end)
                receipts.update((sha(folder/'completion.json')+sha(summary)+'\n').encode());episodes+=1
    folder=HERE/'reports'/arm
    report=read(folder/'both.json')
    assert report['n']==300 and episodes==600
    write(folder/'confirmation_seal.json',dict(arm=arm,selected=sha(HERE/'selected.json'),manifests=manifests,selection_utc=selected['released_utc'],earliest_selected_launch=earliest.isoformat(),latest_selected_finish=latest.isoformat(),complete_native_games=episodes,complete_pairs=300,attempt_exit_codes=dict(codes),ordered_results_sha=receipts.hexdigest(),summary=sha(folder/'both.json'),batches={k:sha(folder/f'{k}.json') for k in ('A','B')},analysis_code=sha(HERE/'results.py'),criteria=sha(HERE/'protocol.json')))
if __name__=='__main__':main()
