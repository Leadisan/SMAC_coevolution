from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'artifacts/vision_advance_20261120/eval'
sys.path.insert(0,str(ROOT/'artifacts/team_tactics_20261119/eval'))
import native
native.HERE=HERE
native.__file__=__file__


def link(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.is_symlink():dst.symlink_to(os.path.relpath(src,dst.parent))
    assert src.resolve(strict=True)==dst.resolve(strict=True)


def prepare():
    for s in ['D1','D2']:
        link(BASE/'manifests'/f'{s}.json',native.manifest(s))
        link(BASE/'games'/s/'split_muster',HERE/'games'/s/'split_muster')
    link(BASE/'arms/split_muster.json',native.arm_path('split_muster'))
    lock=native.read(native.arm_path('split_muster'))
    for a in ('wait','rotate','priority'):
        src=HERE/'skill.py'
        native.write(native.arm_path(a),dict(module=str(src.relative_to(ROOT)),variant=a,
            sources={**lock['sources'],**native.frozen(src),**native.frozen(ROOT/'artifacts/vision_command_20261120/screen_command.py')}))
    sys.path.insert(0,str(native.ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    fresh=generate_manifest(native.read(native.manifest('D1'))['env_args'],100,151400000)
    validate_manifest(fresh); native.write(native.manifest('H'),fresh)
    native.write(HERE/'protocol.json',dict(development='D1 and D2 used for screening; wait and rotate share a route eligibility test, the only difference on matched bindings is one action on owner. Whole-game comparator is split_muster.',holdout='First 100 new seeds starting at 151400000; only selected mechanisms. Primary wins, secondary per-frame paired 4-decision costs, later shots, survival, enemy target switches. Kill opportunities must not use hidden info. No default replacement from development alone.'))


if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='prepare':prepare()
    elif op=='one':native.one(args[0],args[1],int(args[2]),Path(args[3]))
    elif op=='batch':
        split,arms,first,last,workers=args
        jobs=[(split,a,i) for i in range(int(first),1+int(last)) for a in arms.split(',')]
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            for _ in pool.map(native.dispatch,jobs):pass
        print(len(jobs),'completed',flush=True)
