"""Use a round's archived decision modules while retaining the original native executor."""
import importlib
import sys
from pathlib import Path

import engine
from layout import BASELINES, HERE, LEARN, ROOT, arms, checkpoint, lock_path, read, run, scene_manifest, sha


def guarded(r,split,arm):
    assert arm in arms(split)
    lockfile=lock_path(r,arm); lock=read(lockfile); archived=run(r)/'frozen_sources'
    for key,digest in lock['source'].items():
        live=ROOT/key
        src=(archived/key) if arm not in BASELINES and live.is_relative_to(LEARN) else live
        assert sha(src)==digest,key
    assert lock['policies'][arm]==sha(checkpoint(r,arm))
    if arm not in BASELINES:
        assert sha(ROOT/lock['contract'])==lock['contract_sha']
    if split!='development':
        gate=read(HERE/'releases'/f'{split}.json')
        assert gate['round']==int(r) and gate['manifest']==sha(scene_manifest(split))
        assert gate['models']==sha(run(r)/'models.json') and gate['baselines']==sha(HERE/'baseline_lock.json')
    return lockfile


def main():
    op,*args=sys.argv[1:];engine.guard=guarded
    if op=='batch':
        engine.__file__=str(Path(__file__).resolve())
        return engine.batch(*args)
    if op!='one':raise ValueError(op)
    r,_,arm,_,_=args
    if arm not in BASELINES:
        model_lock=read(run(r)/'models.json');module=model_lock.get('runtime_module','direction_runtime')
        if not module.isidentifier():raise ValueError(module)
        archived=run(r)/'frozen_sources'/LEARN.relative_to(ROOT)
        sys.path.insert(0,str(archived));implementation=importlib.import_module(module)
        assert Path(implementation.__file__).resolve()==(archived/f'{module}.py').resolve()
        sys.modules['direction_runtime']=implementation
    return engine.one(*args)

if __name__=='__main__': main()
