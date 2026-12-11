"""Bounded event/binding validation and independent H2 replication, old code frozen."""
from __future__ import annotations
import argparse
import asyncio
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from skill_evolution import pilot as p
from skill_evolution.collaboration_study import study as h2

H1_ARMS=('skip','now','d2','d4')
MODES=('legacy','alternative')
PRIOR=ROOT/'artifacts/research_sequence_v1_20261109'


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def sources():
    result=h2.source_hashes()
    for path in [ROOT/'skill_evolution/timing_study/learning.py',*Path(__file__).parent.glob('*.py')]:
        result[str(path.relative_to(ROOT))]=p.sha(path)
    return result


def prepare(root):
    root=Path(root).resolve()
    if (root/'h1').exists() or (root/'h2').exists():raise FileExistsError(root)
    cfg=p.load_config(5,'protoss');cfg['unit_balance']='native'
    specs={'h1':{'smoke':(2,301000),'fresh':(16,302000)},'h2':{'replication':(32,303000)}}
    manifests={phase:{split:p.generate_manifest(cfg,n,seed) for split,(n,seed) in split_specs.items()}
               for phase,split_specs in specs.items()}
    old,refs=h2.historical_manifests()
    new=[e for by_split in manifests.values() for m in by_split.values() for e in m['episodes']]
    for key in ('sha256','sc2_seed'):
        assert len({e[key] for e in new})==len(new)
        assert not {e[key] for e in new}&{e[key] for e in old}
    frozen=sources()
    for phase in specs:
        protocol={'version':1,'phase':phase,'round':'coverage_followup_v1_20261109','date':'2026-11-09',
            'source_hashes':frozen,'flags':p.FLAGS,'environment':'native Protoss 5v5, 8 loops/step, shared BASE/executor, teacher off',
            'splits':{s:{'count':n,'generation_seed':seed,'manifest_sha256':manifests[phase][s]['sha256']}
                      for s,(n,seed) in specs[phase].items()},
            'historical_manifest_references':refs,'prior_rows_checked':len(old),
            'default_policy_replacement':False,'promotion':False,'training_started':False}
        if phase=='h1':
            protocol.update(arms=H1_ARMS,modes=MODES,max_games=144,
                purpose='Independently validate usable delayed-action coverage of an event AND target-binding patch, not timing-learning superiority.',
                legacy_event='Original retreat actor, HP>=0.30 and 1<cooldown_windows<=3, original residual target selection.',
                alternative_event='First BASE attacking actor with a distinct legal target; choose highest currently visible effective HP alternative, then distance then target id. No future information.',
                change_scope='Event and actor/target binding package changed; original finite shot_commit execution body and 0/2/4/skip unchanged. Not an event-only causal isolation.',
                executor='One fixed actor/target, deadline physical checks only, maximum four slots, existing cooldown proxy/invalidity termination; no rebinding.',
                primary='Paired difference in number of delayed choices (d2/d4) that actually modify BASE actions per full scenario. Also report scenes with at least one delayed modification.',
                secondary='Anchors, physical starts, aborts, actions, distinct first-intervention times, complete-game wins, nonzero within-anchor win labels. Do not train or select on validation outcomes.',
                discovery=str(root/'preflight_alternative.json'),discovery_sha256=p.sha(root/'preflight_alternative.json'),
                preflight_rejections=['Removing HP/cooldown gates reduced delayed coverage; retained as rejected offline proposal.','Adding 1-step lag did not improve original-anchor coverage; original lag grid retained.'],
                independent_validation='Fresh 16 scenes never used in offline proposal formation; smoke separate; preserve all zero-opportunity and failed delays.',
                coverage_gate='Structural/command audit required; positive paired coverage difference with exploratory lower bootstrap bound >0 is evidence for coverage only. Full-game outcomes and label diversity separately reported.',
                interpretation='No learned model, no H1 superiority claim, no old holdout reused. A coverage-positive patch is not a win-improving preference example.')
        else:
            protocol.update(arms=h2.ARMS,max_games=256,
                purpose='Independent replication of fixed-role H2 signal with all original eight branches.',
                previous_protocol=str(PRIOR/'h2/protocol.json'),previous_protocol_sha256=p.sha(PRIOR/'h2/protocol.json'),
                previous_review_sha256=p.sha(PRIOR/'h2/independent_review.json'),
                executor='Exactly original collaboration_study.runtime.Manager; no role, anchor, target, guard or duration change.',
                primary='Previously observed lag4: mean W(ab4)-W(a)-W(b4)+W(skip) over all 32 scenes; combo-vs-skip/a/b4 also required to interpret useful interaction.',
                secondary='All lag0/lag2 effects, positive/negative per-scene interactions, coverage and aborts. No posthoc best-lag selection.',
                inference='Exploratory scene bootstrap 95%; report exact discordances. 32 new groups are bounded replication, not powered proof of a 5 percentage-point effect. Do not pool discovery for confirmation.',
                budget_reason='Twice previous 16-scene development sample, 256 fixed games; no outcome-adaptive extension or stopping.',
                upstream_h1_coverage=str(root/'h1'),upstream_gate='H1 fresh execution/audit complete, not positive efficacy.',
                smoke_gate='Original identical H2 executor already completed 144 games and independent audit; no new H2 executor smoke needed.',
                claim_scope='Fixed shared-information roles; no learned assignment, free scheduler comparison or automatic promotion.')
        write(root/phase/'protocol.json',protocol)
        for split,manifest in manifests[phase].items():write(root/phase/(split+'.json'),manifest)
        for rel in frozen:
            if rel.endswith('.py'):
                target=root/phase/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/rel).read_bytes())
    print(json.dumps({'prepared':str(root),'h1_games':144,'h2_games':256,'new_scenes':50}),flush=True)


def verify(study,split):
    study=Path(study).resolve();protocol=p.read(study/'protocol.json')
    assert all(p.sha(ROOT/rel)==value for rel,value in protocol['source_hashes'].items()),'Frozen source drift'
    manifest=p.read(study/(split+'.json'));p.validate_manifest(manifest)
    assert manifest['sha256']==protocol['splits'][split]['manifest_sha256']
    if protocol['phase']=='h1' and split=='fresh':
        audit=p.read(study/'smoke_audit.json')
        assert audit['status']=='complete' and audit['command_acceptance_passed'] and audit['protocol_sha256']==p.sha(study/'protocol.json')
    if protocol['phase']=='h2':
        prev=Path(protocol['previous_protocol']);assert p.sha(prev)==protocol['previous_protocol_sha256']
        assert p.sha(prev.parent/'independent_review.json')==protocol['previous_review_sha256']
        upstream=Path(protocol['upstream_h1_coverage'])
        assert p.read(upstream/'fresh_execution_status.json')['status']=='complete'
        checked=p.read(upstream/'fresh_audit.json');assert checked['status']=='complete' and checked['command_acceptance_passed']
    return protocol,manifest


def run(study,split,arm,mode=None):
    study=Path(study).resolve();protocol,manifest=verify(study,split)
    if protocol['phase']=='h1':
        from skill_evolution.coverage_followup.runtime import Manager
        assert mode in MODES and arm in H1_ARMS
        p.skill_runtime.load_manager=lambda version='current':lambda **kwargs:Manager(anchor_mode=mode,arm=arm,**kwargs)
        output=study/split/mode/arm
    else:
        from skill_evolution.collaboration_study.runtime import Manager
        assert arm in h2.ARMS and mode is None
        p.skill_runtime.load_manager=lambda version='current':lambda **kwargs:Manager(arm=arm,**kwargs)
        output=study/split/arm
    original=p.runner.write_json
    def provenance(path,data):
        if Path(path).name=='run.json':
            meta={'arm':arm,'split':split,'source_hashes':protocol['source_hashes'],'protocol_sha256':p.sha(study/'protocol.json')}
            if protocol['phase']=='h1':data={**data,'timing_experiment':{**meta,'model_sha256':None},'coverage_experiment':{**meta,'anchor_mode':mode}}
            else:data={**data,'collaboration_experiment':meta}
        original(path,data)
    p.runner.write_json=provenance
    args=p.runner.parser().parse_args(['run',*p.FLAGS,'--manifest',str(study/(split+'.json')),'--output-dir',str(output),'--sc2-path',str(ROOT/'StarCraftII')])
    result=asyncio.run(p.runner.evaluate(args,manifest,'adaptive-skill',output))
    if result['status']!='complete':raise RuntimeError(result['error'])


def batch(study,split):
    study=Path(study).resolve();protocol,_=verify(study,split)
    branches=[(mode,arm) for mode in MODES for arm in H1_ARMS] if protocol['phase']=='h1' else [(None,a) for a in h2.ARMS]
    logs=study/'logs';logs.mkdir(exist_ok=True)
    for mode,arm in branches:
        assert subprocess.run(['pgrep','-x','SC2_x64'],capture_output=True).returncode==1,'SC2 already exists'
        key='_'.join(v for v in (split,mode,arm) if v);print('START '+key,flush=True);started=time.monotonic()
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'run','--study',str(study),'--split',split,'--arm',arm]
        if mode:cmd+=['--mode',mode]
        with (logs/(key+'.log')).open('x') as log:result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        print(f'END {key} exit={result.returncode} seconds={time.monotonic()-started:.1f}',flush=True)
        if result.returncode:raise RuntimeError('Failed '+key+'; preserve logs, no automatic retry')
    write(study/(split+'_execution_status.json'),{'status':'complete','phase':protocol['phase'],'split':split,
        'games':len(branches)*protocol['splits'][split]['count'],'protocol_sha256':p.sha(study/'protocol.json'),'audit_pending':True})


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('prepare');q.add_argument('--root',type=Path,required=True)
    for name in ('run','batch','audit'):
        q=sub.add_parser(name);q.add_argument('--study',type=Path,required=True);q.add_argument('--split',required=True)
        if name=='run':q.add_argument('--arm',required=True);q.add_argument('--mode',choices=MODES)
    a=parser.parse_args()
    if a.cmd=='prepare':prepare(a.root)
    elif a.cmd=='run':run(a.study,a.split,a.arm,a.mode)
    elif a.cmd=='batch':batch(a.study,a.split)
    else:
        from skill_evolution.coverage_followup.analysis import audit
        result=audit(a.study,a.split);write(a.study/(a.split+'_audit.json'),result)
        print(json.dumps({k:result[k] for k in ('status','games','command_acceptance_passed','summary')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
