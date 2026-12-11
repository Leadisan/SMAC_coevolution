"""Learn cutoffs only within a proposed conjunction, using development games."""
import argparse
import collections
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

CYCLE = Path(__file__).resolve().parents[1]
FIELDS = ('cd_loops','ready_in_steps','hp_ratio','target_distance','range_slack','standing_cover','n_lower_routes','best_cover_gain','ally_can_attack_target','ally_ready_on_target')


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(seed):
    return int(hashlib.sha256(str(seed).encode()).hexdigest()[:6],16)%5 == 0


def matches(row, clauses):
    for c in clauses:
        x = row['features'][c['feature']]
        if x is None or (x>c['threshold'] if c['op']=='le' else x<c['threshold']):
            return False
    return True


def summarize(rows, clauses):
    scenes=collections.defaultdict(list)
    for r in rows:
        scenes[r['seed']].append(r)
    fired=[r for r in rows if matches(r,clauses)]
    counts=collections.Counter(r['delta'] for r in fired)
    s_net = sum(sum(r['delta'] for r in group if matches(r,clauses))/len(group) for group in scenes.values())
    return dict(scenes_with_opportunities=len(scenes),anchors=len(rows),deferred=len(fired),deferred_scenes=len({r['seed'] for r in fired}),delay_better=counts[1],delay_worse=counts[-1],same=counts[0],net_per_eligible_scene=s_net/max(1,len(scenes)))


def freeze_rows(round_id, first, last):
    folder = CYCLE/'learning'/f'round_{round_id:03d}'
    folder.mkdir(exist_ok=True)
    dest = folder/'paired_dev.jsonl.gz'
    if dest.exists():
        raise FileExistsError(dest)
    bundles = [json.loads(gzip.decompress(p.read_bytes())) for p in (CYCLE/'data/shards').glob('*.json.gz')]
    bundles = sorted((b for b in bundles if first<=b['scene']<=last),key=lambda x:x['scene'])
    if [b['scene'] for b in bundles] != list(range(first,last+1)):
        raise RuntimeError(f'Incomplete scene range {first}-{last}: {len(bundles)} ready')
    with gzip.open(dest,'wt') as stream:
        for b in bundles:
            for r in b['pairs']:
                stream.write(json.dumps(r,separators=(',',':'))+'\n')
    save(folder/'input.json',dict(first=first,last=last,scenes=len(bundles),zero_opportunities=sum(not b['pairs'] for b in bundles),hash=digest(dest)))
    return folder


def load_rows(folder):
    with gzip.open(folder/'paired_dev.jsonl.gz','rt') as f:
        return [json.loads(v) for v in f]


def cutoffs(rows,clause):
    values=sorted(r['features'][clause['feature']] for r in rows if r['features'][clause['feature']] is not None)
    vals = {v for v in values} if len(set(values))<=12 else {values[round((len(values)-1)*q/10)] for q in range(1,10)}
    vals.add(clause['threshold'])
    return sorted(vals)


def fit(round_id):
    folder=CYCLE/'learning'/f'round_{round_id:03d}'
    model=CYCLE/'model'/f'r{round_id:03d}'
    if (model.with_name(model.name+'-fix')/'client.json').exists():
        model=model.with_name(model.name+'-fix')
    reply=json.loads((model/'client.json').read_text())
    assert not reply.get('is_error'),reply.get('subtype')
    raw=reply['result'].strip()
    start,end=raw.index('{'),raw.rindex('}')+1
    proposal=json.loads(raw[start:end])
    clauses=proposal['clauses']
    assert 1<=len(clauses)<=2 and len({(c['feature'],c['op']) for c in clauses})==len(clauses)
    for c in clauses:
        assert c['feature'] in FIELDS and c['op'] in ('le','ge') and math.isfinite(c['threshold'])
    allrows=load_rows(folder)
    train=[r for r in allrows if not split(r['seed'])]
    reserve=[r for r in allrows if split(r['seed'])]
    ids={r['id'] for r in train}
    if 'evidence' in proposal:
        assert all(isinstance(i,str) and i in ids for i in proposal['evidence']),proposal['evidence']
    save(folder/'proposal.json',proposal)
    alternatives=[]
    for values in itertools.product(*(cutoffs(train,c) for c in clauses)):
        spec=[dict(feature=c['feature'],op=c['op'],threshold=v) for c,v in zip(clauses,values)]
        stat=summarize(train,spec)
        if stat['deferred_scenes']<min(6,len({r['seed'] for r in train})):continue
        # Per-scene averaging avoids turning adjacent anchors into independent matches.
        # Single noisy win flips do not outrank the same average gain spread across more scenes.
        distance=sum(abs(v-c['threshold'])/(1+abs(c['threshold'])) for v,c in zip(values,clauses))
        rank=(round(stat['net_per_eligible_scene'],12),stat['delay_better']-stat['delay_worse'],-distance,-stat['deferred'])
        alternatives.append((rank,spec,stat))
    if alternatives:
        _,spec,trainstat=max(alternatives,key=lambda x:x[0])
    else:
        spec=clauses
        trainstat=summarize(train,spec)
    result=dict(train=trainstat,scene_split_check=summarize(reserve,spec),unfitted_glm_train=summarize(train,clauses),threshold_options=len(alternatives),usage=reply.get('usage'))
    save(folder/'fit.json',result)
    paths=[folder/'proposal.json',folder/'paired_dev.jsonl.gz',folder/'fit.json',model/'client.json',model/'prompt.txt',Path(__file__).resolve()]
    policy=dict(clauses=spec,family=proposal.get('mechanism','GLM timing condition'),provenance={str(p.relative_to(CYCLE)):digest(p) for p in paths})
    dest=folder/'policy.json'
    if dest.exists() and json.loads(dest.read_text())!=policy:raise RuntimeError('Frozen policy differs')
    save(dest,policy)
    print(json.dumps(dict(clauses=spec,summary=result),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cmd',choices=['freeze','fit'])
    parser.add_argument('round',type=int)
    parser.add_argument('first',type=int,nargs='?')
    parser.add_argument('last',type=int,nargs='?')
    a=parser.parse_args()
    if a.cmd=='freeze':freeze_rows(a.round,a.first,a.last)
    else:fit(a.round)
