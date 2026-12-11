"""A separate, predeclared paired test of the locked two-receiver game option."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from run_games import HERE as MAIN, ROOT, BASE, run, write, read, sha, link
HERE=MAIN/'bait_64'
ARM='tracked_bait'
SPLIT='L64'
N=64
run.native.HERE=run.HERE=HERE
run.__file__=str(Path(__file__).resolve())


def prepare():
    sys.path.insert(0,str(run.ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    manifest=generate_manifest(read(MAIN/'manifests/D1.json')['env_args'],N,143880000)
    validate_manifest(manifest)
    for source in list((MAIN/'manifests').glob('*.json'))+list((MAIN/'confirmation_300/manifests').glob('*.json')):
        old=read(source)['episodes']
        for key in ('sha256','sc2_seed'):
            new={e[key] for e in manifest['episodes']}
            assert len(new)==N and not new.intersection(s[key] for s in old)
    write(run.manifest(SPLIT),manifest)
    for a in (ARM,BASE):link(MAIN/'arms'/f'{a}.json',run.arm_path(a))
    write(HERE/'protocol.json',dict(candidate=ARM,arm_sha=sha(run.arm_path(ARM)),base_sha=sha(run.arm_path(BASE)),
        manifest=sha(run.manifest(SPLIT)),issued_utc=run.utc(),dev=sha(MAIN/'reports/D2_32_tracked_bait.json'),
        code=sha(Path(__file__)),n=N,seed=143880000,
        predeclared='Independent seed set. Count all games. Primary paired whole-game wins; promote only with positive exact two-sided McNemar p<.05, and traced complete chase-handoff replication. Secondary: stable three pre-death on same visible enemy; pursuit on bound unit with both units physically moving toward the original receiver anchor in same pull step; two bound receivers issuing accepted attacks at that target with own cooldown resets within three steps post-handoff; same-episode conjunction. Additionally compare with frozen control applying the same bound participants, anchor and time window. Full observed chase does not by itself prove the move caused it.'))


def guard():
    p=read(HERE/'protocol.json')
    assert sha(run.manifest(SPLIT))==p['manifest'] and sha(Path(__file__))==p['code']
    assert (p['arm_sha'],p['base_sha'])==(sha(run.arm_path(ARM)),sha(run.arm_path(BASE)))
    for a in (BASE,ARM): run.verify(read(run.arm_path(a))['sources'])


if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='prepare':prepare()
    if op=='one':
        split,a,i,out=args
        assert split==SPLIT and a in (BASE,ARM)
        guard();run.native.one(split,a,int(i),Path(out))
    if op=='batch':
        guard()
        jobs=[(SPLIT,a,i) for i in range(1,N+1) for a in (BASE,ARM)]
        with ThreadPoolExecutor(max_workers=int(args[0])) as pool:
            for n,_ in enumerate(pool.map(run.dispatch,jobs),1):
                if n%32==0:print(n,'/',len(jobs),flush=True)
    if op=='audit':
        import audit
        audit.HERE=run.native.HERE=run.HERE=HERE
        audit.local.tracker.home=run.home
        audit.audit(SPLIT,ARM,N)
