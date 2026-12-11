"""Final identity audit against manifests and freeze chronology, without reusing holdout for selection."""
from datetime import datetime
from collections import Counter
from pathlib import Path

from prepare import HERE, KINDS, LEARN, ROOT, SEEDS, arms, checkpoint, now, read, sha, write
from bridge.scenarios import validate_manifest
from evaluate import folder_for


def main():
    protocol=read(HERE/'protocol.json')
    historical=read(HERE/'prior_manifests.json')
    overlap={k:set() for k in ('sha256','sc2_seed')}
    for name,digest in historical.items():
        p=ROOT/name
        assert sha(p)==digest
        data=read(p); validate_manifest(data)
        for key in overlap:
            overlap[key].update(ep[key] for ep in data['episodes'])
    manifests=[]
    for seed in SEEDS:
        m=read(LEARN/f'manifest-{seed}.json')
        assert m['sha256']==protocol['nonoverlap_train_manifest_sha256'][str(seed)]
        manifests.append(m)
    for split in ('development','fresh'):
        p=HERE/f'{split}_manifest.json'; m=read(p)
        assert m['sha256']==protocol['splits'][split]['scenario_manifest_sha256'] and sha(p)==protocol['splits'][split]['sha256']
        manifests.append(m)
    for m in manifests:
        validate_manifest(m)
        for key in overlap:
            keys={e[key] for e in m['episodes']}
            assert len(keys)==len(m['episodes']) and not(keys & overlap[key]), (m['seed'],key)
            overlap[key].update(keys)
    hashes=read(HERE/'sources.json')
    for p,ref in hashes.items(): assert sha(ROOT/p)==ref
    lock=read(HERE/'final_models.json'); release=read(HERE/'fresh_release.json')
    assert all(lock['policy_hashes'][arm]==sha(checkpoint(arm)) for arm in arms())
    assert all(sha(HERE/n)==ref for n,ref in release['receipts'].items())
    def dt(s):return datetime.fromisoformat(s)
    cutoff=dt(release['utc'])
    for p in ('final_models.json','selected_rule.json'):
        assert dt(read(HERE/p)['utc'])<=cutoff
    scanned=Counter(); files={}
    for split in ('development','fresh'):
        res=read(HERE/f'{split}_results.json')
        files[split]={f:sha(HERE/f'{split}_{f}.json') for f in ('audit','results','behavior','subgroups')}
        for scene in range(1,res['scenes']+1):
            for arm in arms():
                loc=folder_for(split,arm,scene); lock=read(loc/'completed.json'); p=loc/f"attempt-{lock['attempt']}"; e=read(p/'exit.json')
                if split=='fresh':assert cutoff<=dt(e['started'])
                assert dt(e['started'])<=dt(e['finished']) and e['code']==0
                scanned[split]+=1
        assert scanned[split]==res['games']
    write(HERE/'integrity.json',dict(utc=now(),sources=len(hashes),history=len(historical),manifest_disjoint=True,models_frozen_before_fresh=True,manual_selected_before_fresh=True,results=files,verified_games=scanned))
    print('evaluation hashes, train/holdout manifest and chronological checks passed:',dict(scanned))

if __name__=='__main__':main()
