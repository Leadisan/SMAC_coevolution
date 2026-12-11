"""Verify round receipts and reproduce the reported decision from the frozen criteria."""
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def audited(index):
    k=f'{index:03d}'; ev=HERE/'evaluation'; run=ev/'rounds'/k; learning=HERE/'learning'/f'round_{k}'; model=HERE/'model'/f'r{k}'
    c=read(model/'contract.json'); assert c['decision']=='train' and c['status']=='frozen'
    assert c['prompt_sha256']==digest(model/'prompt.txt') and c['protocol_sha256']==digest(HERE/'PROTOCOL.md')
    assert c['client_sha256']==digest(model/'client.json') and read(model/'live.receipt')['request_count']==1
    a=read(learning/'training_audit.json'); assert a['status']=='complete' and len(a['models'])==6
    m=read(run/'models.json')
    for group in ('revised','control'):
        for s in (171,172,173):
            arm=f'{group}_{s}';p=learning/group/f'seed-{s}'/'policy.json'
            assert digest(p)==m['policies'][arm] and p.stat().st_size>0
    evaluated={}
    for f in sorted(run.glob('*_results.json')):
        r=read(f); split=r['split']; assert r['models']==digest(run/'models.json') and r['manifest']==digest(ev/'manifests'/f'{split}.json')
        assert r['local']==all(r['criteria'][key] for key in ('joint','actual','death','loss'))
        assert r['admit']==all(r['criteria'].values())
        if split=='development': assert (r['scenes'],r['games'])==(64,512)
        else:
            lock=read(ev/'releases'/f'{split}.json'); assert lock['models']==r['models'] and lock['development']==digest(run/'development_results.json') and m['utc']<=lock['utc']
            assert (r['scenes'],r['games'])==(300,1500) and lock['alpha']==r['uncertainty']['alpha']
        evaluated[split]=dict(hash=digest(f),scenes=r['scenes'],games=r['games'],gates=r['criteria'],local=r['local'],admitted=r['admit'])
    return dict(round=index,usage=c['usage'],checkpoints=m['policies'],training_audit=digest(learning/'training_audit.json'),results=evaluated)

if __name__=='__main__':
    rounds=[audited(int(n)) for n in sys.argv[1:]]
    print(json.dumps(rounds,ensure_ascii=False,indent=2))
