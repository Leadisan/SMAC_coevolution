"""Verify all fresh native records, loss-bank independence and human-readable links."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

here=Path(__file__).resolve().parent
old=json.loads((here.parent/"terran/episodes.json").read_text())
read=lambda p: json.loads(p.read_text())
seeds={r["seed"] for r in old}
by_initial=defaultdict(list)
for r in old:
    by_initial[r["initial"]].append(["archive",r["seed"],r["outcome"]])
games=0
for p in sorted(here.glob("games/S*/*/*/result.json")):
    r=read(p)
    assert r["errors"]==0 and r["version"]=="4.10.0.75689"
    for name,key in (("episode.SC2Replay","replay_sha"),("trace.json.gz","trace_sha")):
        assert sha256((p.parent/name).read_bytes()).hexdigest()==r[key]
    if r["arm"]=="join_line":
        assert r["seed"] not in seeds
        seeds.add(r["seed"])
        by_initial[r["initial"]].append([p.parts[-4]+"/"+p.parts[-2],r["seed"],r["outcome"]])
    games+=1
assert games==1200 and len(seeds)==1419
loss_count=sum(any(row[-1]=="loss" for row in members) for members in by_initial.values())
assert loss_count==182
links=0
for page in here.glob("*.md"):
    for path in re.findall(r"\[[^\]]+\]\(([^)]+)\)",page.read_text()):
        assert (page.parent/path).is_file(), (page,path)
        links+=1
out=dict(new_native_results_verified=games,old_and_new_distinct_seeds=len(seeds),unique_native_opening_digests=len(by_initial),
        repeated_opening_digests=[v for v in by_initial.values() if len(v)>1],
        native_distinct_lost_openings=loss_count,verified_links_in_new_case_pages_and_index=links)
(here/"archive_check.json").write_text(json.dumps(out,indent=2))
print(out)
