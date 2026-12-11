"""Frozen H2 role/relative-timing diagnostic; no training or automatic promotion."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from skill_evolution import pilot as p
from skill_evolution.round3 import study as previous

ARMS = ('skip', 'a', 'b0', 'b2', 'b4', 'ab0', 'ab2', 'ab4')
SPLITS = {'smoke': (2, 291000), 'development': (16, 292000)}
DEFAULT_H1_STUDY = ROOT/'artifacts/research_sequence_v1_20261109/h1'


def historical_manifests():
    """Read scenario manifests, never outcomes, for disjointness checks."""
    artifacts = ROOT/'artifacts'
    paths = set(artifacts.rglob('*manifest*.json'))
    for name in ('smoke','screen','confirmation','development','holdout','fresh','regression'):
        paths.update(artifacts.rglob(name+'.json'))
    records, references = [], []
    for path in sorted(paths):
        data = p.read(path)
        if isinstance(data,dict) and data.get('version') == 1 and 'env_args' in data and 'episodes' in data:
            p.validate_manifest(data)
            records.extend(data['episodes'])
            references.append({'path':str(path.relative_to(ROOT)),'sha256':p.sha(path)})
    return records,references


def source_hashes():
    paths = [ROOT/'skill_evolution/behavior_repair/runtime.py',
             ROOT/'skill_evolution/timing_study/runtime.py']
    paths += sorted(Path(__file__).parent.glob('*.py'))
    if not (Path(__file__).parent/'runtime.py').exists():
        raise RuntimeError('Finalize the collaboration runtime before freezing this study')
    return {**previous.sources(), **{str(path.relative_to(ROOT)):p.sha(path) for path in paths}}


def prepare(output, h1_study):
    output, h1_study = Path(output).resolve(), Path(h1_study).resolve()
    if output.exists():
        raise FileExistsError(output)
    config = p.load_config(5,'protoss'); config['unit_balance'] = 'native'
    manifests = {name:p.generate_manifest(config,count,seed) for name,(count,seed) in SPLITS.items()}
    old, references = historical_manifests()
    new = [record for manifest in manifests.values() for record in manifest['episodes']]
    assert len({record['sha256'] for record in new}) == len(new)
    assert len({record['sc2_seed'] for record in new}) == len(new)
    assert not {record['sha256'] for record in new} & {record['sha256'] for record in old}
    assert not {record['sc2_seed'] for record in new} & {record['sc2_seed'] for record in old}
    protocol = {'version':1,'phase':'h2','date':'2026-11-09',
        'purpose':'Estimate additive-scale team interaction of fixed, nonoverlapping roles and prespecified relative delays.',
        'research_goal':'Test method mechanisms with controlled comparisons; win rate is an outcome, not standalone innovation proof.',
        'environment':'native Protoss 5v5, 8 loops/step, shared-information BASE/executors, teacher off',
        'arms':ARMS,'flags':p.FLAGS,'max_games':144,
        'splits':{name:{'count':len(manifest['episodes']),'generation_seed':SPLITS[name][1],
                        'manifest_sha256':manifest['sha256']} for name,manifest in manifests.items()},
        'source_hashes':source_hashes(), 'prior_manifest_files':references,
        'prior_manifest_rows_checked':len(old),
        'upstream_h1_study':str(h1_study),
        'upstream_gate':'Run only after H1 holdout execution and holdout_evaluation.json audit/evaluation complete; completion flags only, no using outcomes to choose candidates, anchors, or delays.',
        'stage_interpretation':'H2 is an independent new diagnostic even if H1 has no demonstrated gain; proceeding does not declare H1 passed or expand a proven method.',
        'anchor':'First joint BASE state where original repaired-kite full actor set and original shot_commit actor are eligible and disjoint; one anchor per episode, identical across all arms.',
        'role_A':'Original complete cooldown_kite group, with measured-progress guard; fixed initial actor membership, original dynamically BASE-bound targets, immediate start, at most four control slots.',
        'role_B':'Original one-actor shot_commit, fixed anchor actor and target; start at anchor plus 0/2/4; physical feasibility rechecked at deadline, no reassigning or rescheduling.',
        'continuation':'Uncontrolled units and waiting intervals use frozen BASE responding to each branch own observations; after each role ends it returns to BASE.',
        'action_ownership':'Role sets are disjoint; role A output then role B output are merged before allocator-history commit. One final action per unit.',
        'abort_handling':'Retain no-anchor games, delayed deaths, invalid targets, early terminals, and missing observations; never count unknown target visibility as kill.',
        'interaction':'I_l = W(ab_l) - W(a) - W(b_l) + W(skip), l in 0,2,4; whole-scene paired labels.',
        'statistics':'Report all prespecified lags, scene-group bootstrap 95% intervals, combo vs skip/A/B; no selecting the best lag for promotion. No-opportunity scenes remain in full-game denominator; common-anchor subset reported separately.',
        'smoke_gate':'All eight arms complete, structural/command/role/deadline and matched-prefix audits pass before development.',
        'claim_scope':'Small shared-information coordination diagnostic; does not test learned local role assignment or superiority over a freely learned scheduler.',
        'training_started':False,'default_policy_replacement':False,'promotion':False}
    p.write(output/'protocol.json',protocol)
    for name,manifest in manifests.items():p.write(output/(name+'.json'),manifest)
    for rel in protocol['source_hashes']:
        if rel.endswith('.py'):
            path=output/'source_snapshot'/rel;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes((ROOT/rel).read_bytes())
    print(json.dumps({'prepared':str(output),'max_games':144,'scenarios':18,'arms':ARMS}),flush=True)


def verify(study, split, *, require_upstream=True):
    study = Path(study).resolve()
    protocol = p.read(study/'protocol.json')
    assert protocol['phase']=='h2' and list(protocol['arms'])==list(ARMS)
    assert all(p.sha(ROOT/rel)==value for rel,value in protocol['source_hashes'].items()),'Frozen H2 execution sources changed'
    manifest=p.read(study/(split+'.json'));p.validate_manifest(manifest)
    assert manifest['sha256']==protocol['splits'][split]['manifest_sha256']
    if require_upstream:
        status=p.read(Path(protocol['upstream_h1_study'])/'holdout_execution_status.json')
        assert status['status']=='complete' and status['phase']=='h1' and status['split']=='holdout', 'H1 has not completed'
        evaluated=p.read(Path(protocol['upstream_h1_study'])/'holdout_evaluation.json')
        assert evaluated['audit']['status']=='complete' and evaluated['evaluation']['status']=='complete', 'H1 evaluation/audit incomplete'
    if split=='development':
        audit=p.read(study/'smoke_audit.json')
        assert audit['status']=='complete' and audit['protocol_sha256']==p.sha(study/'protocol.json'), 'H2 smoke audit missing/stale'
        assert audit['command_acceptance_passed'], 'H2 smoke command failure requires diagnosis'
    return protocol,manifest


def run(study, split, arm):
    from skill_evolution.collaboration_study.runtime import Manager
    study=Path(study).resolve(); protocol,manifest=verify(study,split)
    if arm not in ARMS:raise ValueError(arm)
    p.skill_runtime.load_manager=lambda version='current':lambda **kwargs:Manager(arm=arm,**kwargs)
    original=p.runner.write_json
    def provenance(path,data):
        if Path(path).name=='run.json':
            data={**data,'collaboration_experiment':{'arm':arm,'split':split,
                'protocol_sha256':p.sha(study/'protocol.json'),'source_hashes':protocol['source_hashes']}}
        original(path,data)
    p.runner.write_json=provenance
    output=study/split/arm
    args=p.runner.parser().parse_args(['run',*p.FLAGS,'--manifest',str(study/(split+'.json')),
        '--output-dir',str(output),'--sc2-path',str(ROOT/'StarCraftII')])
    result=asyncio.run(p.runner.evaluate(args,manifest,'adaptive-skill',output))
    if result['status']!='complete':raise RuntimeError(result['error'])


def batch(study, split):
    study=Path(study).resolve();protocol,_=verify(study,split)
    logs=study/'logs';logs.mkdir(exist_ok=True)
    for arm in ARMS:
        check=subprocess.run(['pgrep','-x','SC2_x64'],capture_output=True,text=True)
        if check.returncode!=1:raise RuntimeError('SC2 instance exists or process check failed')
        print('START '+split+' '+arm,flush=True);start=time.monotonic()
        with (logs/(split+'_'+arm+'.log')).open('x') as log:
            result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'run',
                '--study',str(study),'--split',split,'--arm',arm],stdout=log,stderr=subprocess.STDOUT)
        print(f'END {split} {arm} exit={result.returncode} seconds={time.monotonic()-start:.1f}',flush=True)
        if result.returncode:raise RuntimeError(f'{split}/{arm} failed; see preserved log')
    p.write(study/(split+'_execution_status.json'),{'status':'complete','phase':'h2','split':split,
        'arms':ARMS,'games':len(ARMS)*protocol['splits'][split]['count'],
        'protocol_sha256':p.sha(study/'protocol.json'),'audit_pending':True})


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--output',type=Path,required=True);q.add_argument('--h1-study',type=Path,default=DEFAULT_H1_STUDY)
    for name in ('run','batch'):
        q=sub.add_parser(name);q.add_argument('--study',type=Path,required=True);q.add_argument('--split',choices=SPLITS,required=True)
        if name=='run':q.add_argument('--arm',choices=ARMS,required=True)
    args=parser.parse_args()
    if args.command=='prepare':prepare(args.output,args.h1_study)
    elif args.command=='run':run(args.study,args.split,args.arm)
    else:batch(args.study,args.split)


if __name__=='__main__':main()
