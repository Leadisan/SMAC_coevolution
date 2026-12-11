"""Formal three-candidate panel uses common native baseline; freeze before any F300 outcome report."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from run_games import HERE as MAIN, ROOT, BASE, read, sha, write, run, link
HERE=MAIN/'confirmation_300'
SPLIT='F300'
ARM='tracked_bait'
N=300
PANEL=HERE/'panel_lock.json'
RESCUE=MAIN.parent/'rescue'
run.native.HERE=run.HERE=HERE
run.__file__=str(Path(__file__).resolve())


def freeze():
    assert not (HERE/'reports').exists(), 'A formal outcome report already exists'
    link(MAIN/'arms'/f'{ARM}.json',run.arm_path(ARM))
    paths=[run.arm_path('form_only'),run.arm_path(ARM),RESCUE/'arms/rotate2.json']
    write(PANEL,dict(utc=run.utc(),hypotheses=['form_only','tracked_bait','rotate2'],
        candidate_sha={p.stem:sha(p) for p in paths},arm_lock_paths={p.stem:str(p.relative_to(ROOT)) for p in paths},
        paired_control=BASE,paired_control_sha=sha(run.arm_path(BASE)),N=N,manifest=sha(run.manifest(SPLIT)),
        prior_locks=run.pins(HERE/'protocol.json',RESCUE/'formal_lock.json',MAIN/'bait_64/protocol.json'),
        arm_evidence_seen=run.pins(MAIN/'bait_64/reports/L64_64_tracked_bait.json'),
        source=sha(Path(__file__)),native_may_already_be_running=True,outcomes_at_lock='No F300 outcome or subgroup report has been inspected by this panel proposer; only job progress counts, receipts and zero exit status.',
        primary='All three matched binary whole-game win comparisons to the common frozen control on the same 300 scenes, two-sided exact McNemar. Report unadjusted p and apply Holm family-wise alpha .05: sort raw p ascending; compare sequentially with .05/3, .05/2, .05; stop at first rejection failure. Benefit requires positive net and passing Holm. Each plan is executed independently, no stacked interventions. Development, 64-pair pilots and formal scenes are reported separately.',
        secondary='Replicate same bound bait+target, order and joint displacement, followed by both bound receivers actually firing. Public telemetry at execution, hidden replay only for audit, matched control same roles/anchor/time. Compare pre-death same-target three-decision local-superiority over all 300 and following first divergent command. No early stop or post hoc pooling.'))


def guard():
    p=read(PANEL)
    assert p['source']==sha(Path(__file__)) and p['manifest']==sha(run.manifest(SPLIT))
    for a,path in p['arm_lock_paths'].items():
        assert p['candidate_sha'][a]==sha(ROOT/path)
    assert p['paired_control_sha']==sha(run.arm_path(BASE))
    run.verify(read(run.arm_path(ARM))['sources'])


if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='freeze':freeze()
    if op=='one':
        s,a,i,out=args
        assert s==SPLIT and a==ARM
        guard();run.native.one(s,a,int(i),Path(out))
    if op=='batch':
        guard()
        with ThreadPoolExecutor(max_workers=int(args[0])) as pool:
            for i,_ in enumerate(pool.map(run.dispatch,[(SPLIT,ARM,j) for j in range(1,N+1)]),1):
                if i%50==0:print(i,'/',N,flush=True)
    if op=='audit':
        import audit
        audit.HERE=run.native.HERE=run.HERE=HERE
        audit.local.tracker.home=run.home
        audit.audit(SPLIT,ARM,N)
