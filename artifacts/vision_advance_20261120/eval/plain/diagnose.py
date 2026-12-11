"""R-only trigger ablation, kept separate from the predeclared primary evaluation."""
from collections import Counter
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evaluate as primary

A = "advance_plain"
S = "R"
run = primary.run
run.native.HERE = run.HERE = HERE
run.__file__ = str(Path(__file__).resolve())
read, sha, verify, write, pins = run.read, run.sha, run.verify, run.write, run.pins


def prepare():
    primary.link(HERE.parent / "manifests/R.json", run.manifest(S))
    p = HERE.parent / "protocol.json"
    write(HERE / "protocol.json", dict(utc=run.utc(), manifest=sha(run.manifest(S)), main_protocol=sha(p),
        scope="Non-selectable R diagnostic, same 128 development openings. Baseline split_muster, advance and advance_plain. Plain changes only the priority assignment to a reachable threat after a visible front unit loses health or shield. Report paired final wins/losses and observed differences.",
        sources=pins(Path(__file__).resolve(),primary.HERE / "evaluate.py",p)))


def freeze():
    for a in (primary.BASE, primary.ADVANCE):
        primary.link(HERE.parent / "arms" / f"{a}.json", run.arm_path(a))
    main_arm = read(run.arm_path(primary.ADVANCE))
    verify(main_arm["sources"])
    write(run.arm_path(A), {**main_arm, "variant":A})
    write(HERE / "frozen.json", dict(arms={a:sha(run.arm_path(a)) for a in (primary.BASE,primary.ADVANCE,A)},
                                    utc=run.utc(),protocol=sha(HERE / "protocol.json")))


def guard(split, arm):
    assert split==S and arm in (primary.BASE,primary.ADVANCE,A)
    p=read(HERE / "protocol.json")
    assert sha(run.manifest(split))==p["manifest"]
    assert sha(run.arm_path(arm))==read(HERE/"frozen.json")["arms"][arm]
    verify(p["sources"])
    verify(read(run.arm_path(arm))["sources"])

run.guard=guard


def report():
    for a in (primary.BASE,primary.ADVANCE):
        primary.link(HERE.parent / "games"/S/a,HERE/"games"/S/a)
    pairs={};codes=Counter();receipts=hashlib.sha256()
    for a in (primary.BASE,primary.ADVANCE,A):guard(S,a)
    for i,scene in enumerate(read(run.manifest(S))["episodes"],1):
        data={}
        for a in (primary.BASE,primary.ADVANCE,A):
            data[a]=primary.checked(S,a,i,scene)
            d=run.home(S,a,i);rc=read(d/"completion.json")
            receipts.update((sha(d/"completion.json")+rc["sha"]+"\n").encode())
            codes.update(read(p)["code"] for p in d.glob("*/exit.json"))
        assert len({ep["initial_state_sha256"] for ep,_ in data.values()})==1
        for ctrl, cand in ((primary.BASE,A),(A,primary.ADVANCE)):
            ce,ct=data[ctrl];ne,nt=data[cand]
            first=primary.first_difference(ct,nt)
            if first is None:assert ce["outcome"]==ne["outcome"]
            pairs.setdefault(ctrl+"_to_"+cand,[]).append(dict(split=S,scene=i,seed=scene["sc2_seed"],baseline=ce["outcome"],candidate=ne["outcome"],overrides=int(first is not None),actual_first_divergence=first))
    assert codes[0]==3*128
    summaries={k:primary.comparison(v) for k,v in pairs.items()}
    write(HERE/"pairs.json",pairs)
    write(HERE/"summary.json",dict(comparisons=summaries,receipts=receipts.hexdigest(),native_exit_codes=codes,sources=pins(HERE/"pairs.json",HERE/"protocol.json",HERE/"frozen.json")))
    print(summaries,flush=True)


if __name__=="__main__":
    op,*args=sys.argv[1:]
    if op=="one":
        s,a,i,d=args
        guard(s,a);run.native.one(s,a,int(i),Path(d))
    elif op=="batch":
        run.batch(S,A,args[0])
    else:
        {"prepare":prepare,"freeze":freeze,"report":report}[op]()
