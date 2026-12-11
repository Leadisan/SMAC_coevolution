"""Seal the complete development evaluation when no policy reaches confirmation."""
from collections import Counter
import hashlib
from pathlib import Path
from experiment import BASE, FIRST, SECOND, STUDY, HERE, SIZES, home, pins, read, sha, write


def close():
    reports = HERE/"reports"
    evidence = [HERE/"protocol.json", HERE/"previous_manifests.json"]
    assessment = {}
    for arm,groups in ((FIRST,["D1","D2"]),(SECOND,["D1","D2","R"])):
        dev = reports/arm/"development.json"
        audit = STUDY/"audit"/(arm+"_"+"_".join(groups)+"_summary.json")
        first,a = read(dev),read(audit)
        evidence.extend([dev,audit, reports/arm/"development_receipts.json",HERE/"arms"/(arm+".json")])
        assert a["arm"]==arm and a["splits"]==groups
        if arm==FIRST:
            passed = first["net"] > 0 and min(s["net"] for s in first["strata"]["split"].values()) >= 0
            gains = [first["net"]]
        else:
            replica = reports/arm/"R.json"
            evidence.extend([replica,reports/arm/"R_receipts.json"])
            fresh = read(replica)
            passed = first["net"] > 0 and fresh["net"] > 0
            gains = [first["net"],fresh["net"]]
        behavior = a["contract_passed"] and a["natural_joint_retreat_episodes"]>=1
        assessment[arm] = dict(nets=gains,behavior_gate=behavior,win_gate=passed)
        assert not (behavior and passed)
    assert not (HERE/"selected.json").exists()
    assert all(not (HERE/"games"/s).exists() for s in ("A","B"))
    hashes = hashlib.sha256()
    attempts = Counter()
    total = 0
    for split,arms in (("D1",(BASE,FIRST,SECOND)),("D2",(BASE,FIRST,SECOND)),("R",(BASE,SECOND))):
        for i in range(1,SIZES[split]+1):
            for arm in arms:
                scene = home(split,arm,i)
                receipt = read(scene/"completion.json")
                result = scene/str(receipt["attempt"])/"result.json"
                assert sha(result) == receipt["sha"]
                hashes.update((sha(scene/"completion.json")+receipt["sha"]+"\n").encode())
                attempts.update(read(exit_file)["code"] for exit_file in scene.glob("*/exit.json"))
                total += 1
    assert total==attempts[0]==640
    write(HERE/"development_decision.json",dict(
        selected=None,retain=BASE,arms=assessment,unique_native_games=total,
        native_exit_codes=dict(attempts),digest=hashes.hexdigest(),confirmation_games=0,
        evidence=pins(*evidence, Path(__file__).resolve())))


if __name__ == "__main__":
    close()
