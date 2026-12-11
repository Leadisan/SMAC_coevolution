"""Store round-specific executable source copies before freezing native policies."""
from pathlib import Path
import shutil
import sys

from overlap import checked
from layout import HERE, ROOT, LEARN, TRAINED, checkpoint, now, read, run, sha, source_hashes, write


def main(r,contract):
    if not (run(r)/'disjoint.json').exists(): write(run(r)/'disjoint.json',checked())
    label=LEARN/f'round_{int(r):03d}'/'runtime_module.txt'
    module=label.read_text().strip() if label.is_file() else 'direction_runtime'
    assert module.isidentifier() and (LEARN/f'{module}.py').is_file()
    files=[*LEARN.glob('*.py'),HERE/'judge.py',HERE/'layout.py',HERE/'engine.py',HERE/'version_engine.py',Path(contract).resolve()]
    if label.is_file():files.append(label)
    for path in files:
        destination=run(r)/'frozen_sources'/path.relative_to(ROOT)
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists(): assert sha(destination)==sha(path)
        else: shutil.copyfile(path,destination)
    archived=run(r)/'frozen_sources'
    for rel in ('SMAC_skills','artifacts/route_return_v2_20261119'):
        mount=archived/rel
        if not mount.exists(): mount.symlink_to(ROOT/rel,target_is_directory=True)
        assert mount.resolve()==(ROOT/rel).resolve()
    model_file = run(r)/'models.json'
    if not model_file.exists():
        cp=Path(contract).resolve()
        assert cp.is_file() and (LEARN/f'round_{int(r):03d}'/'training_audit.json').is_file()
        sources=read(HERE/'baseline_lock.json')['source'].copy()
        inference=[p for p in files if p.parent==LEARN and ('features' in p.stem or p.name.startswith(('features_', 'direction_', 'pair_', 'model_')))]
        sources.update(source_hashes(inference+[LEARN/f'{module}.py',HERE/'judge.py',HERE/'version_engine.py']))
        model_hashes={arm:sha(checkpoint(r,arm)) for arm in TRAINED}
        write(model_file,dict(utc=now(),round=int(r),source=sources,policies=model_hashes,contract=str(cp.relative_to(ROOT)),contract_sha=sha(cp),archived_source_hashes=source_hashes(files),runtime_module=module))
    book=read(model_file)
    for p in files:
        key=str(p.relative_to(ROOT))
        if key in book['source']: assert book['source'][key]==sha(p)
    print('frozen',r,book['policies'])

if __name__=='__main__':main(*sys.argv[1:])
