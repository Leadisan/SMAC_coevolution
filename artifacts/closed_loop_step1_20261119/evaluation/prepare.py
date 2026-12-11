"""Pre-commit native evaluation, two gates, common checkpoints, paired metrics, and split identities."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'SMAC_skills/sc2_skill_adapter'),str(ROOT)]
from bridge.scenarios import generate_manifest,validate_manifest

SEEDS=(171,172,173)
SPLITS={'development':(1911001,8),'fresh':(1922001,24)}
PLANS=('injured','old')
KINDS=('parent','human','control','revised')
def read(path):
    return json.loads(Path(path).read_text())
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,obj):
    data=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    with Path(path).open('x') as out:
        out.write(data)
def now():
    return datetime.now(timezone.utc).isoformat()
def actor_seeds(kind):
    return (172,) if kind in ('human','parent') else SEEDS
def arm_for(plan,kind,seed):
    return f'{plan}_{kind}_{172 if kind in ("parent","human") else seed}'
def arms():
    return ['rule']+[arm_for(p,k,s) for p in PLANS for k in KINDS for s in actor_seeds(k)]
def prepare():
    latest=ROOT/'artifacts/return_choices_20261118'
    files=read(latest/'scenes/prior_manifest_index.json')
    for f in (latest/'scenes/discovery_manifest.json',latest/'scenes/validation_manifest.json',latest/'followup/confirmation_manifest.json'):
        files[str(f.relative_to(ROOT))]=sha(f)
    seeds=set()
    hashes=set()
    for name,h in files.items():
        path=ROOT/name
        assert sha(path)==h,name
        m=read(path)
        validate_manifest(m)
        seeds.update(e['sc2_seed'] for e in m['episodes'])
        hashes.update(e['sha256'] for e in m['episodes'])
    write(HERE/'historical_manifests.json',files)
    historical={'manifests':len(files),'seeds':len(seeds),'hashes':len(hashes)}
    env_args=read(latest/'followup/confirmation_manifest.json')['env_args']
    split_receipts={}
    for split,(master,n) in SPLITS.items():
        m=generate_manifest(env_args,n,master)
        validate_manifest(m)
        sh={e['sha256'] for e in m['episodes']}
        se={e['sc2_seed'] for e in m['episodes']}
        assert len(sh)==len(se)==n and not (sh&hashes or se&seeds)
        for s in SEEDS:
            planned_train=generate_manifest(env_args,140,45116101+(s-171)*1000)
            assert sh.isdisjoint(e['sha256'] for e in planned_train['episodes']) and se.isdisjoint(e['sc2_seed'] for e in planned_train['episodes'])
        p=HERE/f'{split}_manifest.json'
        write(p,m)
        split_receipts[split]=dict(scenes=n,file_sha256=sha(p),manifest_sha256=m['sha256'],min_seed=min(se),max_seed=max(se))
        hashes.update(sh)
        seeds.update(se)
    write(HERE/'protocol.json',dict(frozen=now(),source_sha256=sha(__file__),historical=historical,splits=split_receipts,arms=arms(),
        environment='Native symmetric SMACv2 Protoss 5 vs 5, same underlying map config, pairing by independent whole game scene.',
        primary='All-scene wins with P1 injured gate <=.8. Per-seed gained/lost and within-scene mean of three head seeds; 20000 scene cluster bootstrap resamples with fixed heads. Confirm chosen scheduling and full P0 x P1 cross.',
        baseline='Pure rule once per scene. Parent and all additional skills use one guided v8 seed172 walker + immediate bound target attack on accepted cold move followed by bound-target legal cooldown<=8. P0 omits only injury condition.',
        conditions='Pre-first accepted cooldown move in this invocation; cd>8 with >=1 strictly lower projected-exposure legal cardinal move. Unavailable/unknown retained. Human heuristic chooses smallest predicted covering enemy count; prefers old logits among tied moves.',
        local_primary='For each invocation with a pre-first-move cold lower-exposure direction, take FIRST such state. Report selected lower, actual owner displacement, comparable post-exposure decreases/draws/increases, unobservable deaths or changed visible-enemy roster, and joint confirmed displacement + observed lower per all opportunities. Real reduction is distinct from predicted direction selection.',
        health='While option owns Stalker report stepwise effective-health loss. At the first gated action in each supported call record fixed owner HP ratio t+4 or terminal and death, in all arms including no-route cases at aggregation.',
        post_move='Calls with any accepted cold move, observed actual move, post-move bound-target-ready legal opportunity, accepted bound attack plus cooldown reset, submitted attack without observed reset. Auto-fire may also reset cooldown. No target-hit attribution.',
        matched='Match joint/state prefixes vs parent before first route gate, including team-manager sha, original frozen RNN and gate. First possible choice per scene compared in same state across all contenders. Entire-game changes analyzed separately.',
        interaction='Difference in P1-P0 win difference between upgraded and parent library; descriptive fixed-seed paired scene-bootstrap. Individual seed independent of shared base, no proof of generalization over base models.',
        costs='17 full game arms per scene. Dev eight (136 games) and independently frozen 24 (408 games). Never release fresh before explicit upper deployment freeze.'))
if __name__=='__main__':prepare()
