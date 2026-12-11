"""Predeclared independent 300-opening confirmation for the baseline and the frozen composition."""
from concurrent.futures import ProcessPoolExecutor
import datetime,json
from experiment import HERE,native,run_job,write,digest

ARMS=("join_line","both_tracks")
STAGES={f"Confirm{k+1}":283200000+1000*k for k in range(3)}

def prepare_confirmation():
    frozen=native.read(HERE/"freeze.json")
    for name,h in frozen["file_hashes"].items():
        assert digest(HERE/name)==h,name
    env=native.load_config(5,"terran");env["unit_balance"]="native"
    for stage,start in STAGES.items():
        dest=HERE/"panels"/(stage+".json")
        if not dest.exists():
            manifest=native.generate_manifest(env,100,start)
            native.validate_manifest(manifest)
            write(dest,manifest)
    reg=HERE/"confirmation_freeze.json"
    if not reg.exists():
        assert not any((HERE/"games").glob("Confirm*"))
        write(reg,dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),arms=list(ARMS),
             starts=STAGES,n_each=100,prior_freeze=digest(HERE/"freeze.json"),script=digest(HERE/"confirmation.py"),
             manifests={s:digest(HERE/"panels"/(s+".json")) for s in STAGES},
             criterion="pairwise complete-game outcome, ≥270/300 intended absolute target, no fitting or selection based on either independent panel"))
    tags=native.read(reg);assert digest(HERE/"confirmation.py")==tags["script"]
    return tags

if __name__=="__main__":
    import sys
    t=prepare_confirmation()
    if len(sys.argv)>1 and sys.argv[1]=="prepare":print(t);sys.exit()
    assert sum(1 for p in (HERE/"games").glob("Test*/*/*/result.json"))==96
    jobs=[(s,arm,i) for s in STAGES for i in range(1,101) for arm in ARMS]
    with ProcessPoolExecutor(7) as ex:
        for row in ex.map(run_job,jobs):print(*row,flush=True)
