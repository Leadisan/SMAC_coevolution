"""Seal the paired screening records and checksums before any finalist enters D3."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from evaluate import HERE, SIZES, arm_path, home, manifest, pins, read, sha, verify, write


def seal():
    decision_path = HERE / "screen_decision.json"
    decision = read(decision_path)
    verify(decision["hashes"])
    candidates = [row["arm"] for row in decision["rows"]]
    sets = ("D1", "D2", "C")
    assert all(not (HERE / "games" / "D3" / arm).exists() for arm in candidates)
    assert all(not (HERE / "games" / group).exists() for group in ("E", "F"))
    files = [decision_path, HERE / "screen_protocol.json", HERE / "protocol.json",
             Path(__file__).resolve(), *(manifest(group) for group in sets)]
    inventory = {}
    for arm in ["split_muster", *candidates]:
        completions = sha256()
        exits = Counter()
        games = 0
        for group in sets:
            for index in range(1, SIZES[group] + 1):
                folder = home(group, arm, index)
                receipt = folder / "completion.json"
                latest = read(receipt)
                attempt = folder / str(latest["attempt"])
                assert sha(attempt / "result.json") == latest["sha"]
                assert read(attempt / "exit.json")["code"] == 0
                exits.update(read(p)["code"] for p in folder.glob("*/exit.json"))
                games += 1
                completions.update(f"{group} {index} {sha(receipt)} {latest['sha']}\n".encode())
        inventory[arm] = dict(completed=games, exit_codes=dict(exits),
                              ordered_sha256=completions.hexdigest())
        files.append(arm_path(arm))
        if arm != "split_muster":
            reports = HERE / "reports" / arm
            for group in sets:
                files.extend([reports / f"{group}.json", reports / f"{group}_pairs.json"])
    write(HERE / "screen_seal.json",
          dict(selected=decision["selected"], records=inventory, files=pins(*files)))
    print("Screen sealed", inventory, flush=True)


if __name__ == "__main__":
    seal()
