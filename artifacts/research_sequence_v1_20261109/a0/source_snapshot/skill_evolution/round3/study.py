"""Round 3: distinct behavior packages, fresh screening and sealed confirmation."""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from skill_evolution import pilot as p
from skill_evolution.round3 import runtime as rt
from skill_evolution.round3.audit import compare

SPLITS={'smoke':(2,250000),'screen':(32,251000),'confirmation':(48,252000)}
SPECS={
    'cooldown_kite': {'behavior':'Cold ranged attack -> strictly safer legal move that retains current target range.',
        'event':'First legal differing proposal, not restricted to first retreat.',
        'scope':'Initial eligible ranged attackers only; respect original retreat-step cap.',
        'end':'No eligible original actor, four slots, or episode end.'},
    'shot_commit': {'behavior':'Lock one retreating actor to its initial legal in-range target until a cooldown-reset firing proxy.',
        'event':'HP fraction >= .30, cooldown in (one, three] control windows; choose lowest actor ID.',
        'scope':'One fixed actor and target; other actions remain baseline.',
        'end':'Cooldown-reset proxy after submitted attack, actor death, target invisible/illegal/out of range, four slots, or episode end.'},
    'precision_volley': {'behavior':'Reallocate current attack group using known attribute/shield-aware damage estimates.',
        'event':'Accurate budget allocation changes a legal attack target.',
        'scope':'Initial attack group; preserve all nonattack actions/roles.',
        'end':'No changed allocation, a new attacker outside initial group, four slots, or episode end.'}}


def sources():
    files=list((ROOT/'skill_evolution/round2').glob('*.py'))+list(Path(__file__).parent.glob('*.py'))
    return {**p.frozen_sources(),**{str(q.relative_to(ROOT)):p.sha(q) for q in sorted(files)}}


def frozen_selection(study):
    selection=p.read(study/'selection.json')
    assert selection['protocol_sha256']==p.sha(study/'protocol.json')
    assert selection['selection_sha256']==p.digest({k:v for k,v in selection.items() if k!='selection_sha256'})
    assert all(p.sha(study/f'screen_{cid}_comparison.json')==value
               for cid,value in selection['comparison_sha256'].items())
    assert set(selection['comparison_sha256'])==set(rt.CANDIDATES)
    return selection


def prepare(output,coverage):
    output,coverage=Path(output).resolve(),Path(coverage).resolve()
    if output.exists(): raise FileExistsError(output)
    diagnostic=p.read(coverage)
    assert diagnostic['status']=='complete'
    assert diagnostic['total_episodes']==48 and diagnostic['all_recorded_BASE_actions_identical']
    assert diagnostic['all_proposals_pure_and_legal'] and diagnostic['coverage_and_diversity_gate']
    assert all(diagnostic['candidates'][c]['covered_episodes']>=12 for c in rt.CANDIDATES)
    assert all(p.sha(ROOT/rel)==value for rel,value in diagnostic['source_hashes'].items()),'Stale offline replay'
    cfg=p.load_config(5,'protoss'); cfg['unit_balance']='native'
    manifests={name:p.generate_manifest(cfg,n,seed) for name,(n,seed) in SPLITS.items()}
    groups=[e['sha256'] for m in manifests.values() for e in m['episodes']]
    seeds=[e['sc2_seed'] for m in manifests.values() for e in m['episodes']]
    assert len(set(groups))==len(groups) and len(set(seeds))==len(seeds)
    old=[]
    for name in ('pilot_v1_20261108','pilot_v2_20261108','round2_v1_20261108'):
        folder=ROOT/'artifacts/skill_evolution'/name
        for path in folder.glob('*.json'):
            data=p.read(path)
            if isinstance(data,dict) and data.get('version')==1 and 'env_args' in data and 'episodes' in data:
                old.extend(data['episodes'])
    assert not set(groups)&{e['sha256'] for e in old}
    assert not set(seeds)&{e['sc2_seed'] for e in old}
    protocol={'version':3,'objective':'complete-episode paired win difference for enabling each behavior package',
        'date':'2026-11-09','environment':'SC2 4.10 / SMACv2 10gen_protoss / native Protoss 5v5 / shared legal allied observations',
        'flags':p.FLAGS,'candidates':SPECS,'candidate_order':rt.CANDIDATES,
        'budget':{'max_activations_per_episode':rt.MAX_ACTIVATIONS,'max_slots_per_activation':rt.MAX_SLOTS,
                  'minimum_baseline_steps_between_windows':rt.GAP,'max_window_slots_per_episode':12},
        'activation':'First eligible proposal, then earliest eligible after each bounded window and two baseline-only steps. Initial actor membership fixed within each window.',
        'native_skill_boundary':'External windows survive native four-step adaptive reselection; actual role/target histories remain aligned with executed allocator actions.',
        'label':'One ITT terminal delta_win per independent scene. Never duplicate episode labels onto later policy-induced calls.',
        'offline_coverage':{'path':str(coverage),'sha256':p.sha(coverage),'purpose':'prior developmental trace replay and behavior diversity only; no counterfactual win evidence'},
        'splits':{k:{'count':len(m['episodes']),'sha256':m['sha256'],'generation_seed':SPLITS[k][1]} for k,m in manifests.items()},
        'smoke':'plain/BASE full observation-action-feedback-result identity; all candidate complete paired audits',
        'screen':{'net_wins_min':2,'ranking':'net wins descending, lost wins ascending, fixed candidate order; select at most one'},
        'confirmation':{'net_wins_min':2,'combined_net_wins_min':6,'execution_failure_games_max':0,
            'stronger_claim':'confirmation-only one-sided exact McNemar p <= 0.05, in addition to repeated-positive gate',
            'sealed':'No confirmation outcome access before selection.json freeze. No runner-up retry on this set.'},
        'training':'No invocation-tree fit in this behavior-formation study; repeat-call episode labels do not identify individual invocation benefit.',
        'promotion':'Research candidate only; no default policy replacement. Confirmed point estimate does not establish cross-race/scale generalization.',
        'no_qualifier':'Stop at screen gate; retain negative and neutral evidence; do not change thresholds/candidates in this study.',
        'source_hashes':sources()}
    p.write(output/'protocol.json',protocol)
    p.write(output/'offline_coverage.json',diagnostic)
    for name,manifest in manifests.items(): p.write(output/(name+'.json'),manifest)
    for rel in protocol['source_hashes']:
        if rel.endswith('.py'):
            q=output/'source_snapshot'/rel; q.parent.mkdir(parents=True,exist_ok=True)
            q.write_bytes((ROOT/rel).read_bytes())
    print(json.dumps({'prepared':str(output),'max_games':234,'source_files':len(protocol['source_hashes'])}))


def run(study,split,arm,output):
    study,output=Path(study).resolve(),Path(output).resolve()
    protocol=p.read(study/'protocol.json')
    assert sources()==protocol['source_hashes'],'Frozen source changed'
    manifest=p.read(study/(split+'.json')); p.validate_manifest(manifest)
    assert manifest['sha256']==protocol['splits'][split]['sha256']
    if arm=='plain': assert split=='smoke'
    if split!='smoke':
        identity=p.read(study/'smoke_identity.json')
        assert identity['identity'] and identity['status']=='complete'
        assert identity['protocol_sha256']==p.sha(study/'protocol.json')
        for cid in rt.CANDIDATES:
            audit=p.read(study/f'smoke_{cid}_comparison.json')
            assert audit['status']=='complete' and audit['protocol_sha256']==p.sha(study/'protocol.json')
    if split=='confirmation':
        selection=frozen_selection(study)
        assert selection['selected'] and arm in ('base',selection['selected'])
    if arm!='plain':
        p.skill_runtime.load_manager=lambda version='current':lambda **kwargs:rt.Manager(arm=arm,**kwargs)
    old_write=p.runner.write_json
    def with_provenance(path,data):
        if Path(path).name=='run.json':
            data={**data,'round3_experiment':{'arm':arm,'candidate_id':arm if arm in rt.CANDIDATES else None,
                'split':split,'protocol_sha256':p.sha(study/'protocol.json'),'source_hashes':protocol['source_hashes']}}
        old_write(path,data)
    p.runner.write_json=with_provenance
    args=p.runner.parser().parse_args(['run',*p.FLAGS,'--manifest',str(study/(split+'.json')),
        '--output-dir',str(output),'--sc2-path',str(ROOT/'StarCraftII')])
    result=asyncio.run(p.runner.evaluate(args,manifest,'adaptive-skill',output))
    if result['status']!='complete': raise RuntimeError(result['error'])


def select(study,results):
    eligible=[c for c in rt.CANDIDATES if results[c]['summary']['net_wins']>=2]
    rank=sorted(eligible,key=lambda c:(-results[c]['summary']['net_wins'],
                                     results[c]['summary']['lost_wins'],rt.CANDIDATES.index(c)))
    data={'selected':rank[0] if rank else None,'ranking':rank,
          'status':'selected_for_independent_confirmation' if rank else 'no_candidate_meets_screen_gate',
          'summaries':{c:r['summary'] for c,r in results.items()},
          'protocol_sha256':p.sha(study/'protocol.json'),
          'comparison_sha256':{c:p.sha(study/f'screen_{c}_comparison.json') for c in rt.CANDIDATES}}
    data['selection_sha256']=p.digest(data)
    p.write(study/'selection.json',data)


def confirm(study,cid,result):
    selection=frozen_selection(study)
    screen=p.read(study/f'screen_{cid}_comparison.json')
    s,c=screen['summary'],result['summary']
    assert result['candidate_id']==screen['candidate_id']==selection['selected']==cid
    assert result['protocol_sha256']==screen['protocol_sha256']==p.sha(study/'protocol.json')
    assert Path(result['base']).resolve()==(study/'confirmation/base').resolve()
    assert Path(result['other']).resolve()==(study/'confirmation'/cid).resolve()
    good,bad=c['gained_wins'],c['lost_wins']; n=good+bad
    one_sided=sum(math.comb(n,i) for i in range(good,n+1))/2**n if n else 1.
    checks={'screen_net_at_least_2':s['net_wins']>=2,'confirmation_net_at_least_2':c['net_wins']>=2,
            'combined_net_at_least_6':s['net_wins']+c['net_wins']>=6,
            'no_execution_failures':s['execution_failure_games']==c['execution_failure_games']==0}
    repeated=all(checks.values())
    p.write(study/'confirmation_decision.json',{'candidate_id':cid,'checks':checks,
        'repeated_positive_gate':repeated,'confirmation_one_sided_exact_p':one_sided,
        'stronger_confirmed_gain_gate':repeated and one_sided<=.05,
        'status':('confirmed_positive_on_this_distribution' if repeated and one_sided<=.05 else
                  ('repeated_positive_exploratory' if repeated else 'not_admitted')),
        'training_started':False,'default_policy_replaced':False,
        'protocol_sha256':p.sha(study/'protocol.json')})


def batch(study,stage):
    study=Path(study).resolve(); logs=study/'logs'; logs.mkdir(exist_ok=True)
    if stage=='smoke': arms=['plain','base',*rt.CANDIDATES]
    elif stage=='screen': arms=['base',*rt.CANDIDATES]
    else:
        cid=frozen_selection(study)['selected']
        if cid is None:
            print('STOP: no candidate meets fixed screening gate',flush=True); return
        arms=['base',cid]
    for arm in arms:
        check=subprocess.run(['pgrep','-x','SC2_x64'],capture_output=True,text=True)
        if check.returncode!=1: raise RuntimeError('An SC2 process exists or process check failed')
        name=stage+'_'+arm; print('START '+name,flush=True); start=time.monotonic()
        with (logs/(name+'.log')).open('x') as log:
            result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'run',
                '--study',str(study),'--split',stage,'--arm',arm,'--output',str(study/stage/arm)],
                stdout=log,stderr=subprocess.STDOUT)
        print(f'END {name} exit={result.returncode} seconds={time.monotonic()-start:.1f}',flush=True)
        if result.returncode: raise RuntimeError(f'{name} failed; inspect its log')
    if stage=='smoke':
        p.write(study/'smoke_identity.json',compare(study/'smoke/plain',study/'smoke/base',identity=True))
    results={}
    for arm in arms:
        if arm in ('base','plain'): continue
        result=compare(study/stage/'base',study/stage/arm)
        p.write(study/f'{stage}_{arm}_comparison.json',result); results[arm]=result
        print(json.dumps({'split':stage,'arm':arm,**result['summary']}),flush=True)
    if stage=='screen': select(study,results)
    elif stage=='confirmation': confirm(study,cid,results[cid])
    print('STAGE COMPLETE '+stage,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare'); q.add_argument('--output',type=Path,required=True); q.add_argument('--coverage',type=Path,required=True)
    q=sub.add_parser('run'); q.add_argument('--study',type=Path,required=True); q.add_argument('--output',type=Path,required=True)
    q.add_argument('--split',choices=SPLITS,required=True); q.add_argument('--arm',choices=('plain','base',*rt.CANDIDATES),required=True)
    q=sub.add_parser('batch'); q.add_argument('--study',type=Path,required=True); q.add_argument('--stage',choices=SPLITS,required=True)
    a=parser.parse_args()
    if a.command=='prepare':prepare(a.output,a.coverage)
    elif a.command=='run':run(a.study,a.split,a.arm,a.output)
    else:batch(a.study,a.stage)


if __name__=='__main__': main()
