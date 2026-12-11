"""Seal the full evidence set after the pre-registered judge has completed."""
from collections import Counter
import hashlib
import sys

from layout import ARMS, HERE, ROOT, game, lock, manifest, now, read, rnd, sha, write


def seal(round_id,split):
    r=int(round_id); report_path=rnd(r)/f'{split}_report.json'; report=read(report_path)
    frozen=read(lock(r,'K1_Pr'))
    for path,digest in frozen['source'].items():assert sha(ROOT/path)==digest
    assert report['model']==sha(lock(r,'K1_Pr')) and report['baseline']==sha(lock(r,'K1_P0'))
    independent=split!='development'; release=None
    if independent:
        release=read(HERE/'releases'/f'{split}.json')
        assert release['candidate']==report['model'] and release['baselines']==report['baseline'] and release['manifest']==report['manifest']
        for path,digest in release['disjoint'].items():assert sha(ROOT/path)==digest
    m=read(manifest(split)); digest=hashlib.sha256(); exits=Counter(); times=[]
    for i,scene in enumerate(m['episodes'],1):
        for arm in ARMS:
            home=game(r,split,arm,i); done=read(home/'completed.json'); key=done['attempt']
            for a in range(1,key+1):
                exit_info=read(home/f'attempt-{a}'/'exit.json');exits[str(exit_info['code'])]+=1
                if a!=key:assert exit_info['code']!=0
            result=home/f'attempt-{key}'/'result.json'; res=read(result); assert done['result_sha256']==sha(result) and exit_info['code']==0
            assert res['episode']['scenario_sha256']==scene['sha256'] and res['manifest_sha256']==report['manifest']
            times.append(exit_info['started']); digest.update(f'{i}/{arm} {sha(home/"completed.json")} {done["result_sha256"]}\n'.encode())
    assert report['native_games']==exits['0']==len(times) and (not independent or release['utc']<=min(times))
    doc=dict(utc=now(),round=r,split=split,completed_native_games=len(times),all_attempt_codes=exits,earliest_completed_attempt_started=min(times),latest_completed_attempt_started=max(times),ordered_receipt_and_result_SHA256=digest.hexdigest(),report_sha256=sha(report_path),manifest_sha256=sha(manifest(split)),fit_freeze_sha256=sha(lock(r,'K1_Pr')),source_lock_sha256=sha(lock(r,'K1_P0')),release_sha256=sha(HERE/'releases'/f'{split}.json') if independent else None)
    dest=rnd(r)/f'{split}_seal.json';write(dest,doc);print(doc['completed_native_games'],doc['all_attempt_codes'])

if __name__=='__main__':seal(*sys.argv[1:])
