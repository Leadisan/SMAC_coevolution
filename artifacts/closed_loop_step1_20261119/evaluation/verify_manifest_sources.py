"""Check every referenced evaluation and historical manifest hash without opening prior outcomes."""
from prepare import HERE, ROOT, STUDY, SEEDS, read, sha
from bridge.scenarios import validate_manifest
if __name__=='__main__':
    prior=read(HERE/'historical_manifests.json')
    ev=read(HERE/'protocol.json')['splits']
    all_classes={t:set() for t in ('sha256','sc2_seed')}
    for name,h in prior.items():
        path=ROOT/name
        assert sha(path)==h
        m=read(path);validate_manifest(m)
        for key in all_classes:all_classes[key].update(e[key] for e in m['episodes'])
    for split,rec in ev.items():
        path=HERE/f'{split}_manifest.json'
        assert sha(path)==rec['file_sha256']
        m=read(path);validate_manifest(m)
        for key in all_classes:
            part={e[key] for e in m['episodes']}
            assert len(part)==rec['scenes'] and all_classes[key].isdisjoint(part)
            all_classes[key].update(part)
    for seed in SEEDS:
        m=read(STUDY/'learning'/f'manifest-{seed}.json');validate_manifest(m)
        for key in all_classes:
            part={e[key] for e in m['episodes']}
            assert len(part)==140 and all_classes[key].isdisjoint(part)
            all_classes[key].update(part)
    print('No overlap across actual planned and executing scene sets',len(prior),{k:len(v) for k,v in all_classes.items()})
