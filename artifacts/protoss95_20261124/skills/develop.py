"""Register immutable candidate controllers and run paired development-only games."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, os, sys, shutil, gzip
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.dont_write_bytecode=True
OLD=ROOT/'artifacts/dual_track_20261122/protoss'
sys.path.insert(0,str(OLD))
import runner
from confirmation import reuse
DIR=HERE/'development'
runner.HERE=runner.native.HERE=DIR
n=runner.native
os.environ['TMPDIR']=str(DIR/'tmp')
BASE='giant_cover_switch'
CYCLE=ROOT/'artifacts/cycle_20261122/protoss'
def setup(arms):
    for d in ('tmp','arms','manifests'):(DIR/d).mkdir(parents=True,exist_ok=True)
    for stage in ('learn','fresh','dev','train1','train2','train3','stratum_stalkers3'):
        panel=HERE.parent/'trials' if stage.startswith('train') or stage.startswith('stratum') else CYCLE
        m=n.read(panel/'manifests'/f'{stage}.json');n.write(n.manifest(stage),m)
    src=HERE/'formation.py'
    for arm in arms:
        if arm==BASE:continue
        extras=[]
        if arm in ('guarded_model','pulse_current','ready_model'):
            src=HERE/'action_gate.py';extras=[HERE/f for f in ('combat.cpp','combat.so','policy.py')]
        elif arm in ('opening_unavoidable','opening_supported','opening_confirm','opening_repeated'):
            src=HERE/'fire_before_meet.py';extras=[HERE/f for f in ('policy.py','combat.cpp','combat.so','contact_policy.py','contact_physics.cpp','contact_physics.so','fire_features.py','movement_estimate.py','fire_tree.json')]
        elif arm in ('imitate_one','imitate_full','imitate_confident','imitate_ensemble'):
            src=HERE/'successor_policy.py';extras=[HERE/f for f in ('policy.py','combat.cpp','combat.so','contact_policy.py','contact_physics.cpp','contact_physics.so','successor_features.inc','successor_model.inc','successor_physics.cpp','successor_physics.so','successor_fit.json','fit_successor.py','build_successor.py')]
        elif arm in ('scheduled_fire','scheduled_confident','scheduled_timer'):
            src=HERE/'scheduled_policy.py';extras=[HERE/f for f in ('policy.py','combat.cpp','combat.so','contact_policy.py','contact_physics.cpp','contact_physics.so','fire_features.py','movement_estimate.py','fire_tree.json','fire_time.json','fit_fire.py','fit_fire_time.py','build_scheduled.py','scheduled_physics.cpp','scheduled_physics.so')]
        elif arm in ('escort_trio','escort_all','escort_pair'):
            src=HERE/'escort_policy.py';extras=[HERE/f for f in ('policy.py','combat.cpp','combat.so','contact_policy.py','contact_physics.cpp','contact_physics.so','escort_physics.cpp','escort_physics.so','escort_orders.inc','escort_search.inc','build_escort.py')]
        elif arm in ('release_zero','release_contact'):
            src=HERE/'release_policy.py';extras=[HERE/f for f in ('policy.py','combat.cpp','combat.so','contact_policy.py','contact_physics.cpp','contact_physics.so','release_physics.cpp','release_physics.so','fire_features.py','movement_estimate.py','fire_tree.json','fit_fire.py','build_release.py')]
        elif arm in ('resume_base','resume_contact','repeat_contact'):
            src=HERE/'continuation_policy.py';extras=[HERE/f for f in ('policy.py','combat.cpp','combat.so','contact_policy.py','contact_physics.cpp','contact_physics.so','continuation_physics.cpp','continuation_physics.so','continuation_features.inc','continuation.inc','continuation.json','fit_continuation.py','build_continuation.py')]
        elif arm in ('long_group','sure_step','paired_cast'):
            src=HERE/'horizon_grid.py';extras=[HERE/f for f in ('policy.py','combat.so','combat.cpp','combat_grid.cpp','combat_grid.so')]
        elif arm in ('meet_then_combat','meet_keep_roles','meet_allow_shot'):
            src=HERE/'handoff.py';extras=[HERE/f for f in ('receivers.py','policy.py','combat.cpp','combat.so')]
        elif arm in ('lane_commit_once','lane_first'):
            src=HERE/'lane_commit.py';extras=[HERE/f for f in ('lane_policy.py','movement_estimate.py','movement_tree.json','fit_movement.py')]
        elif arm in ('lane_verified','lane_forecast'):
            src=HERE/'lane_policy.py';extras=[HERE/f for f in ('movement_estimate.py','movement_tree.json','fit_movement.py')]
        elif arm=='tactic_router':
            src=HERE/'tactic_router.py';extras=[HERE/f for f in ('receivers.py','action_gate.py','policy.py','combat.cpp','combat.so','native_physics.cpp','contact_policy.py','build_contact.py','contact_physics.cpp','contact_physics.so','contact_fit.py','contact_fit.json','meet_gate.py','meet_gate.json')]
        elif arm=='region_guard':
            src=HERE/'region_guard.py';extras=[HERE/f for f in ('action_gate.py','policy.py','combat.cpp','combat.so','native_physics.cpp','contact_policy.py','build_contact.py','contact_physics.cpp','contact_physics.so','contact_fit.py','contact_fit.json')]
        elif arm in ('contact_by_spawn','contact_sign_by_spawn'):
            src=HERE/'region_policy.py';extras=[HERE/f for f in ('policy.py','combat.cpp','combat.so','native_physics.cpp','contact_policy.py','build_contact.py','contact_physics.cpp','contact_physics.so','contact_fit.py','contact_fit.json')]
        elif arm in ('glm_contact4','learned_contact4','contact_off7','glm_contact7'):
            src=HERE/'contact_policy.py';extras=[HERE/f for f in ('policy.py','combat.cpp','combat.so','native_physics.cpp','build_contact.py','contact_physics.cpp','contact_physics.so','contact_fit.py','contact_fit.json')]
        elif arm in ('impact_delay','impact_block','pending_fire'):
            src=HERE/'native_policy.py';extras=[HERE/f for f in ('policy.py','combat.cpp','combat.so','build_native.py','native_physics.cpp','native_physics.so')]
        elif arm in ('giant_debt','isolated_meet'):src=HERE/'receivers.py'
        elif arm.startswith('flow_'):src=HERE/'gather_flow.py'
        else:src=HERE/'formation.py'
        base=n.read(OLD/'arms'/(BASE+'.json'))
        base.update(module=str(src.relative_to(ROOT)),variant=arm)
        for d in [src,*extras]:base['sources'].update(n.frozen(d))
        f=n.arm_path(arm)
        if f.exists():assert n.read(f)==base
        else:n.write(f,base)

def batch(group):
    with reuse():
        for task in group:runner.job(task)
    return len(group)

def run(split,names,start,end,workers):
    tasks=[(split,a,i) for i in range(start,end+1) for a in names if not (n.home(split,a,i)/'complete.json').exists()]
    with ProcessPoolExecutor(workers) as pool:
        print('native results',sum(pool.map(batch,[tasks[k:k+5] for k in range(0,len(tasks),5)])),flush=True)

def fetch(path):
    r=json.load((path/'result.json').open())
    return r['episode']['outcome'],r['episode']['initial_state_sha256']
def report(split,names,begin,end):
    for a in names:
        d={}
        for i in range(begin,end+1):
            panel=HERE.parent/'trials' if split.startswith('train') or split.startswith('stratum') else CYCLE
            ref=panel/'games'/split/BASE/f'{i:03d}'/'1'
            q=n.home(split,a,i)/'1'
            if (q/'result.json').is_file() and (ref/'result.json').is_file():
                x,first=fetch(ref);y,sec=fetch(q);assert first==sec
                d[x+'/'+y]=d.get(x+'/'+y,0)+1
        print(split,a,d)
if __name__=='__main__':
    op,stage,arms,lo,hi,*rest=sys.argv[1:];names=arms.split(',')
    setup(names)
    if stage=='trainbank':
        phases=['train1','train2','train3']
    elif stage=='archive_dev':phases=['learn','dev']
    else:phases=[stage]
    for split in phases:
        if op=='run':run(split,names,int(lo),int(hi),int(rest[0]))
        report(split,names,int(lo),int(hi))
