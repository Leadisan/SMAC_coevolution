"""One fixed 300-pair evaluation, independent from the reported 64-pair pilot."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from run_games import HERE as MAIN, ROOT, BASE, run, write, read, sha, link
HERE=MAIN/'confirmation_300'
ARM='form_only'
SPLIT='F300'
N=300
run.native.HERE=run.HERE=HERE
run.__file__=str(Path(__file__).resolve())


def prepare():
    sys.path.insert(0,str(run.ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    ep=generate_manifest(read(MAIN/'manifests/D1.json')['env_args'],N,143890000)
    validate_manifest(ep)
    new_seeds={x['sc2_seed'] for x in ep['episodes']}
    new_scenes={x['sha256'] for x in ep['episodes']}
    assert len(new_seeds)==len(new_scenes)==N
    for folder in (MAIN/'manifests',ROOT/'artifacts/vision_advance_20261120/eval/manifests'):
        for source in folder.glob('*.json'):
            old=read(source)['episodes']
            assert not new_seeds.intersection(s['sc2_seed'] for s in old)
            assert not new_scenes.intersection(s['sha256'] for s in old)
    write(run.manifest(SPLIT),ep)
    for arm in (ARM,BASE):
        link(MAIN/'arms'/f'{arm}.json',run.arm_path(arm))
    assert read(MAIN/'selection.json')['arm_sha']==sha(run.arm_path(ARM))
    write(HERE/'protocol.json',dict(arm=ARM,selection=sha(MAIN/'selection.json'),
        baseline_sha=sha(run.arm_path(BASE)),arm_sha=sha(run.arm_path(ARM)),
        manifest=sha(run.manifest(SPLIT)),seed=143890000,pairs=N,
        issued_after_pilot=sha(MAIN/'reports/fresh_64_form_only.json'),
        criterion='All 300 unique, matched native full-game pairs; frozen candidates, no interim selection. A positive paired difference and exact two-sided McNemar p<0.05 for admission. Primary evidence solely these 300 pairs. The 64-pair pilot stays separately reported.',
        code=sha(Path(__file__)),prepared=run.utc()))


def guard():
    pr=read(HERE/'protocol.json')
    assert pr['manifest']==sha(run.manifest(SPLIT)) and pr['code']==sha(Path(__file__))
    assert (pr['arm_sha'],pr['baseline_sha'])==(sha(run.arm_path(ARM)),sha(run.arm_path(BASE)))
    for arm in (ARM,BASE):run.verify(read(run.arm_path(arm))['sources'])


if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='prepare':prepare()
    if op=='one':
        split,arm,i,out=args
        assert split==SPLIT and arm in (ARM,BASE)
        guard()
        run.native.one(split,arm,int(i),Path(out))
    if op=='batch':
        guard()
        jobs=[(SPLIT,a,i) for i in range(1,N+1) for a in (BASE,ARM)]
        with ThreadPoolExecutor(max_workers=int(args[0])) as pool:
            for n,_ in enumerate(pool.map(run.dispatch,jobs),1):
                if n%50==0:print(n,'/',len(jobs),flush=True)
    if op=='audit':
        import audit
        audit.HERE=run.native.HERE=run.HERE=HERE
        audit.local.tracker.home=run.home
        audit.audit(SPLIT,ARM,N)
