"""Exhaustively compare historical native manifests by structure, regardless of filename."""
from pathlib import Path
from prepare import HERE, ROOT, SPLITS, read, write, sha
from bridge.scenarios import validate_manifest


def validate():
    initial=read(HERE/'historical_manifests.json')
    files={}
    seen={k:set() for k in ('sha256','sc2_seed')}
    scanned=0
    for path in (ROOT/'artifacts').rglob('*.json'):
        if HERE.parent in path.parents:
            continue
        scanned+=1
        value=read(path)
        if not isinstance(value,dict) or not {'env_args','episodes'} <= value.keys() or not value['episodes']:
            continue
        first=value['episodes'][0]
        if not isinstance(first,dict) or not seen.keys() <= first.keys():
            continue
        validate_manifest(value)
        files[str(path.relative_to(ROOT))]=sha(path)
        for field in seen:
            seen[field].update(e[field] for e in value['episodes'])
    assert all(files.get(p)==h for p,h in initial.items())
    datasets=[read(HERE/f'{split}_manifest.json') for split in SPLITS]
    samples=[e for m in datasets for e in m['episodes']]
    for field,all_values in seen.items():
        assert all_values.isdisjoint(e[field] for e in samples)
    supplemental={p:h for p,h in files.items() if p not in initial}
    write(HERE/'historical_supplement.json',{'status':'passed','pre_run_files':len(initial),'all_manifest_files':len(files),
          'post_run_json_files_scanned':scanned,'extra_files_sha256':supplemental,
          'historical_distinct_values':{k:len(v) for k,v in seen.items()},'evaluation_overlap':{'sha256':0,'sc2_seed':0},
          'current_train_disjoint': 'Independently verified by audit.py for each split.'})


if __name__=='__main__':
    validate()
