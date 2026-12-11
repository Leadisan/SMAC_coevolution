"""Validate online gating against all stored first-only development trajectories."""
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from first_full import COURSE,EVAL,HERE,NATIVE,OUT,ROOT,STUDY,read,save,sha,trace
from timing_runtime import CONTRACT,compile_timing,make_policy,matches_timing
from timing_once import TimingOnceMatch

DEST=HERE/'once-parity'
POLICY=STUDY/'learning/round_004/policy.json'
KEYS=('step','timing_state_before','timing_state_after','before_sha256','base_actions','actions','masks','started',
      'eligible','owner','target','elapsed','option_end','timing_choice_eligible','timing_offer','timing_features',
      'timing_deferred','timing_recheck','direction_gate','direction_changed','native_submissions','terminated')


def cohort_rows(cohort):
    return [c for c in read(OUT/cohort/'scene_detail.json') if c['plan']==3]


def run():
    doc=read(POLICY);assert doc['max_deferrals_per_game']==1
    gate=compile_timing(doc); summaries=[]; selected=[]
    for cohort in ('scheduler','course'):
        records=cohort_rows(cohort);assert len(records)==64
        chosen={}
        for c in records:
            ref=c['one_shot'];rows=trace(ref);used=False;first=None;suppressed=[]
            for r in rows:
                matching=r['timing_choice_eligible'] and matches_timing(r['timing_features'],gate)
                assert r['timing_deferred']==bool(matching and not used)
                if used and matching: suppressed.append(r['step'])
                if r['timing_deferred']:
                    assert r['actions']==r['base_actions'];used=True;first=r['step']
            assert first==c['anchor'] and rows[-1]['step']==ref['steps']
            rec=read(STUDY/ref['receipt'])
            assert sha(Path(rec['episode']['replay']))==ref['replay_sha']
            category='no_trigger' if not used else 'later_matches_suppressed' if suppressed else 'single_match'
            chosen.setdefault(category,c['scene'])
            summaries.append(dict(cohort=cohort,scene=c['scene'],seed=c['seed'],anchor=first,suppressed=suppressed,steps=len(rows)))
        assert set(chosen)=={'no_trigger','single_match','later_matches_suppressed'}
        selected.extend((cohort,n,k) for k,n in chosen.items())
    obj=dict(checked_development_games=len(summaries),checked_steps=sum(r['steps'] for r in summaries),
        matches_gate=sum(r['anchor'] is not None for r in summaries),additional_matching_steps_suppressed=sum(len(r['suppressed']) for r in summaries),
        extra_matches_in_games=sum(bool(r['suppressed']) for r in summaries),
        policy_sha256=sha(POLICY),runtime_sha256=sha(HERE/'timing_once.py'),selected=selected)
    save(DEST/'reused.json',obj);save(DEST/'development_cases.json',summaries);return selected


def one(cohort,i):
    c=next(x for x in cohort_rows(cohort) if x['scene']==i); ref=c['one_shot'];rows=trace(ref)
    meta=read(COURSE/'manifest.json' if cohort=='course' else EVAL/'manifests/development.json')
    cfg=meta['episodes'][i-1];folder=DEST/cohort/f'{i:03d}';folder.mkdir(parents=True,exist_ok=True)
    result=folder/'result.json';replay=folder/'episode.SC2Replay'
    if result.exists():
        old=read(result);assert sha(replay)==old['archive']['replay_sha256'];return
    sys.path.insert(0,str(ROOT/'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    helper=previous_helpers()
    match=TimingOnceMatch(cfg,meta['env_args'],folder,read(CONTRACT),make_policy('K1'),plan='injured',rng_seed=cfg['sc2_seed'],timing=read(POLICY))
    try:
        assert match.initial_state_sha256==ref['initial']
        seen=0; suppress=0;used=0
        while not match.done:
            actual,_=match.step();auth=rows[seen];seen+=1
            for k in KEYS:
                assert json.dumps(actual[k],sort_keys=True)==json.dumps(auth[k],sort_keys=True),(cohort,i,seen,k)
            assert used==actual['timing_once_used_before'];used+=int(actual['timing_deferred'])
            assert used==actual['timing_once_used_after'];suppress+=int(actual['timing_once_suppressed_after_cap'])
        epi=match.finish(replay);archive=helper.prior.verify_replay(replay,epi['steps'])
        assert epi['outcome']==ref['outcome'] and seen==ref['steps']==epi['steps']
        assert epi['timing_once_first_step']==c['anchor'] and used==epi['timing_once_deferrals']
        save(result,dict(cohort=cohort,scene=i,seed=cfg['sc2_seed'],episode=epi,archive=archive,suppressed=suppress,
                         matched_full_actions_and_state_steps=seen,reference=ref))
    finally:match.close()


def job(item):
    cohort,i,kind=item;dest=DEST/cohort/f'{i:03d}';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'native.log').open('a') as log:
        child=subprocess.run([NATIVE,Path(__file__).resolve(),'one',cohort,str(i)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    if child.returncode:raise RuntimeError((dest/'native.log').read_text()[-3000:])
    return read(dest/'result.json')


if __name__=='__main__':
    if sys.argv[1]=='one':one(sys.argv[2],int(sys.argv[3]))
    else:
        samples=run()
        with ThreadPoolExecutor(max_workers=6) as pool: recs=list(pool.map(job,samples))
        summary=read(DEST/'reused.json');summary.update(actual_deployments=len(recs),native_matched_steps=sum(r['matched_full_actions_and_state_steps'] for r in recs))
        save(DEST/'summary.json',summary);print(summary)
