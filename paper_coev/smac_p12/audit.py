"""Cryptographic & causal pre-blind audit for SMACv2 P12 (`gemini-4-neon-high`)."""
from coach import *
from paper_coev.protocol import digest


def config():
    regular = {a: dict(stage=key(a, 3)) for a in ARMS}
    regular["base"] = dict(stage="base")
    return dict(
        id={**regular, **{k: dict(stage="113", disable=k) for k in ("noT", "noD", "neither")}},
        ood=regular,
    )


def verify(partial=False):
    for m in ["base", "coach", "train"] + ([] if partial else ["analysis"]):
        for line in (Z / (m + ".sha256")).read_text().splitlines():
            h, p = line.split(maxsplit=1)
            assert sha(Path(p)) == h, f"Manifest mismatch: {p}"
    cfg = {}
    logs = []
    dev_hash = None
    union = {}
    tests = {
        "id": [panel(i) for i in range(IDFIRST, IDFIRST + TEST)],
        "ood": [panel(i) for i in range(SHIFT, SHIFT + OOD)],
    }
    token = lambda u: digest({k: v for k, v in u.items() if k not in ("seed", "meta")})
    holdout = set(token(v) for t in tests.values() for v in t)
    assert len(holdout) == TEST + OOD

    for s in SEEDS:
        d = path(s)
        for a, r in calls():
            k = node(a, r)
            if partial and not (d / "plans" / (k + ".json")).exists():
                continue
            f = d / "calls" / k
            info = read(f / "accepted.json")
            q = f / info["attempt"]
            meta = read(q / "result.json")
            data = build(s, a, r)
            assert info["receipt"] == meta and read(q / "schema.json") == schema_for(r)
            assert (q / "prompt.txt").read_text() == prompt(data)
            assert meta["prompt_sha256"] == sha(q / "prompt.txt") and meta["events_sha256"] == sha(q / "events.jsonl")
            raw = read(q / "response.json")
            assert digest(raw) == meta["response_sha256"]
            plan, drops = accept(data, raw)
            assert plan == read(d / "plans" / (k + ".json")) and drops == info["dropped"]
            assert (
                meta["provider"] == PROVIDER
                and meta["model_requested"] == MODEL
                and meta["model_reported"] == MODEL
                and meta["status"] == "complete"
                and meta["returncode"] == 0
            )
            assert (d / (key(a, r - 1) + ".json")).stat().st_mtime <= meta["started_unix"]
            logs.append(dict(team=s, phase=k, discarded=drops, **meta))

        for a, r, k in [("base", 0, "base")] + list(tasks()):
            p = d / (k + ".json")
            if partial and not p.exists():
                continue
            row = read(p)
            cfg[f"{s}/{k}"] = sha(p)
            assert row["ck"] == sha(ck(s) if not r else d / (k + ".pt"))
            h = [e["initial_state_hash"] for e in row["dev"]]
            if dev_hash is None:
                dev_hash = h
            assert h == dev_hash and len(set(h)) == DEV
            assert [e["seed"] for e in row["dev"]] == list(range(DEVFIRST, DEVFIRST + DEV))
            if not r:
                continue
            prev = read(d / (key(a, r - 1) + ".json"))
            assert row["parent_model"] == prev["ck"] and row["parent"] == key(a, r - 1)
            exp_rng = s * 100 + r + (50 if a == "ippo" else 0)
            assert row["rng"] == exp_rng and row["actor_change"] > 0
            lib, tac = decision(s, a, r, prev)
            assert lib == row["bank"] and tac == row["tactics"]
            if a in ("ppo", "ippo"):
                assert not lib and tac == blank()
            elif not needs_plan(a, r):
                assert lib == prev["bank"] and tac == prev["tactics"]
            else:
                assert (d / "plans" / (node(a, r) + ".json")).stat().st_mtime <= (d / (k + ".pt")).stat().st_mtime
                t_on, d_on = bits(a, r)
                if not t_on:
                    assert tac == prev["tactics"]
                if not d_on:
                    assert lib == prev["bank"]
                assert lib[: len(prev["bank"])] == prev["bank"]
            assert len(row["ledger"]) == BATCHES and len(row["usage"]) == len(lib)
            assert len(row["weights"]) == dim(lib)
            for v in row["ledger"]:
                assert v["steps"] == H * N and len(v["updates"]) == 4 and np.isfinite(v["updates"]).all() and v["updates"][0][2] < 0.002
            low = trainseed(s, r)
            for i, e in enumerate(row["training_resets"], low):
                assert e["seed"] == i and i < low + 20000
                assert union.setdefault(i, e["initial_state_hash"]) == e["initial_state_hash"], (s, k, i)

    assert not any(token(panel(i)) in holdout for i in list(range(DEVFIRST, DEVFIRST + DEV)) + list(union))
    print("stages", len(cfg), "requests", len(logs), "unique starts", len(union), flush=True)
    if partial:
        return
    exp_cfg = len(SEEDS) * (1 + len(list(tasks())))
    exp_logs = len(SEEDS) * len(calls())
    assert len(cfg) == exp_cfg, (len(cfg), exp_cfg)
    assert len(logs) == exp_logs, (len(logs), exp_logs)
    for phase in ["train", "play", "coach"]:
        assert (Z / f"logs/{phase}.exit").read_text().strip() == "0"
    save(Z / "requests.json", logs)
    rec = dict(
        stages=cfg,
        requests=sha(Z / "requests.json"),
        deploy=digest(config()),
        panels=digest(tests),
        dev=dev_hash,
        training_hashes=sorted(set(union.values())),
        analysis=sha(Z / "analysis.sha256"),
    )
    if (Z / "sealed.json").exists():
        assert read(Z / "sealed.json") == rec
    else:
        save(Z / "sealed.json", rec)


if __name__ == "__main__":
    verify("partial" in sys.argv)
