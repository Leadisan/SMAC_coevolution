"""Native study interface with immutable candidate locks and budgeted paired batches."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'artifacts/vision_advance_20261120/eval'
ORIGINAL=ROOT/'artifacts/team_opt_20261119/eval'
sys.path.insert(0,str(ORIGINAL))
import run
run.HERE=run.native.HERE=HERE
run.__file__=str(Path(__file__).resolve())
BASE='split_muster'
ARMS=('isolate','bait','form_wait','form_only','hold')
read,sha,write=run.read,run.sha,run.write


def link(src, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.is_symlink():
        dest.symlink_to(os.path.relpath(src,dest.parent))
    assert dest.resolve(strict=True)==src.resolve(strict=True)


def prepare():
    for split in ('D1','D2'):
        link(OLD/'manifests'/f'{split}.json',run.manifest(split))
        link(OLD/'games'/split/BASE,HERE/'games'/split/BASE)
    link(OLD/'arms'/f'{BASE}.json',run.arm_path(BASE))
    if not run.manifest('fresh').exists():
        sys.path.insert(0,str(run.ADAPTER))
        from bridge.scenarios import generate_manifest,validate_manifest
        manifest=generate_manifest(read(run.manifest('D1'))['env_args'],64,143870000)
        validate_manifest(manifest)
        prior=[ep for p in (OLD/'manifests').glob('*.json') for ep in read(p)['episodes']]
        for key in ('sha256','sc2_seed'):
            assert not {e[key] for e in prior}&{e[key] for e in manifest['episodes']}
        write(run.manifest('fresh'),manifest)
    write(HERE/'protocol.json',dict(manifests={s:sha(run.manifest(s)) for s in ('D1','D2','fresh')},
        trials='D1 first 24 openings, all five alternatives. Positive net paired wins or increased isolated states without net loss and measurable behavior can proceed to 32 D2 development openings. Revisions are separate arms. Selection uses development only. Fresh 64 pairs for a frozen selection. Full success requires independent win gain with exact paired 95% support and verified intended action. Nontriggers stay in denominator.',
        arms=list(ARMS),first_three='Same visible enemy with at least two physical/legal allies, strictly more such allies than visible sources covering anyone (1-2), for three consecutive decisions strictly before first native death.'))
    for arm in ARMS:
        register(arm,'tactics_v1.py')


def register(arm,filename):
    src=HERE/filename
    sources={**read(run.arm_path(BASE))['sources'],**run.pins(src,HERE/'run_games.py',ROOT/'artifacts/vision_command_20261120/screen_command.py')}
    run.verify(sources)
    write(run.arm_path(arm),dict(module=str(src.relative_to(ROOT)),variant=arm,sources=sources))


def guard(split,arm):
    assert sha(run.manifest(split))==read(HERE/'protocol.json')['manifests'][split]
    if split=='fresh' and arm!=BASE:
        assert read(HERE/'selection.json')['arm_sha']==sha(run.arm_path(arm))
    run.verify(read(run.arm_path(arm))['sources'])


if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='prepare':
        prepare()
    if op=='one':
        split,arm,i,d=args
        guard(split,arm)
        run.native.one(split,arm,int(i),Path(d))
    if op=='batch':
        split,arms,n,w=args
        inds=range(1,int(n)+1)
        for a in arms.split(','): guard(split,a)
        jobs=[(split,a,i) for i in inds for a in arms.split(',')]
        with ThreadPoolExecutor(max_workers=int(w)) as pool:
            for j,_ in enumerate(pool.map(run.dispatch,jobs),1):
                if j%20==0:print(j,'/',len(jobs),flush=True)
    if op=='register':
        register(*args)
    if op=='select':
        a,=args
        write(HERE/'selection.json',{'arm':a,'arm_sha':sha(run.arm_path(a))})
