"""Read the two frozen G demonstration panels and cache selected whole episodes."""
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

if __package__:
    from .baseline import STUDY, G_ARM_SHA256, sha256
    from .features import FeatureBuilder
    from .paths import output_path
else:
    from baseline import STUDY, G_ARM_SHA256, sha256
    from features import FeatureBuilder
    from paths import output_path


HERE = Path(__file__).resolve().parent
DEMO = STUDY / "data_g_demo"
DEFAULT_CACHE = HERE / "runs/cache"
MANIFEST_HASH = {"nat": "b5f0bd849e83274ef0beb49e398491bb3fd10393ff4b5d33cd2042e1faa0a506",
                 "hard": "d461ea38b94d4df820f5fc02bd85268f852fc17f1fdbf0b4b661dfd12e857664"}
_spec = importlib.util.spec_from_file_location("frozen_gdemo_reader", DEMO / "load.py")
reader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reader)


def _digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class DemoEpisode:
    path: Path
    opening: str  # scenario configuration SHA; the dataset does not contain the native initial-state digest
    seed: str
    digest: str  # raw compressed source shard SHA
    steps: int
    subset: str
    schema: str
    cache: Path
    teacher: str = G_ARM_SHA256


def gdemo_files(roots, cache_dir=DEFAULT_CACHE):
    """Index only the small metadata arrays. The full raw beat arrays stay on disk."""
    if not roots:
        return []
    cache = output_path(cache_dir)
    schema = _digest({p.name: sha256(p) for p in (Path(__file__), HERE / "features.py", HERE / "data.py",
                                                   DEMO / "load.py")})
    items = []
    seen_subsets = set()
    for raw in roots:
        root = Path(raw).resolve() if str(raw) not in MANIFEST_HASH else DEMO / str(raw)
        if root.parent != DEMO or root.name not in MANIFEST_HASH:
            raise ValueError(f"--gdemo-root must refer to data_g_demo/nat or hard: {raw}")
        subset = root.name
        if subset in seen_subsets:
            raise ValueError(f"duplicate G demonstration subset {subset}")
        seen_subsets.add(subset)
        manifest = json.loads((STUDY / "trials/manifests" / f"gdemo_{subset}.json").read_text())
        declared = manifest.pop("sha256")
        if declared != MANIFEST_HASH[subset] or _digest(manifest) != declared:
            raise ValueError(f"unexpected demonstration manifest: {subset}")
        expected = {ep["sc2_seed"]: ep["sha256"] for ep in manifest["episodes"]}
        if len(expected) != len(manifest["episodes"]):
            raise ValueError(f"duplicate seeds in {subset} manifest")
        visited = set()
        for path in sorted(root.glob("part_*.npz")):
            digest = sha256(path)
            with np.load(path, allow_pickle=False) as z:
                seeds, openings, lens = z["seed"], z["sha"], z["len"]
            if seeds.shape != openings.shape or seeds.shape != lens.shape or seeds.ndim != 1:
                raise ValueError(f"bad demonstration shard index: {path}")
            for seed, opening, steps in zip(seeds, openings, lens):
                seed, opening = int(seed), str(opening)
                if seed in visited or expected.get(seed) != opening or not 1 <= int(steps) <= 200:
                    raise ValueError(f"duplicate seed, wrong manifest identity, or invalid length: {path} {seed}")
                visited.add(seed)
                dest = cache / "gdemo" / schema / subset / digest / f"{seed}.npz"
                items.append(DemoEpisode(path, opening, str(seed), digest, int(steps), subset, schema, dest))
        if visited != expected.keys():
            raise ValueError(f"incomplete demonstration subset: {subset} ({len(visited)} of {len(expected)})")
    return items


def _validate_game(g, source):
    if (int(g["seed"]) != int(source.seed) or str(g["sha"]) != source.opening
            or g["subset"] != source.subset or g["shard"] != source.path.name):
        raise ValueError("demonstration does not match its indexed manifest record")
    t = source.steps
    if int(g["len"]) != t or int(g["beat_of_last"]) != t-1 or not np.array_equal(g["beat"], np.arange(t)):
        raise ValueError("invalid demonstration decision timeline")
    shapes = dict(ally=(t, 5, 9), enemy=(t, 5, 7), legal=(t, 5, 11), flags=(t, 5, 5),
                  move=(t, 5, 4, 2), base=(t, 5), exec=(t, 5))
    if any(g[k].shape != shape for k, shape in shapes.items()):
        raise ValueError("invalid demonstration field shape")
    legal, flags, move = g["legal"], g["flags"], g["move"]
    if not np.isin(legal, [0, 1]).all() or flags.dtype.kind not in "ui" or np.any(flags > 7):
        raise ValueError("invalid demonstration action mask or flag bits")
    if not np.array_equal((flags & 4) != 0, legal[:, :, 6:]):
        raise ValueError("recorded attack availability flag disagrees with the native legal mask")
    moves = legal[:, :, 2:6].astype(bool)
    if not np.isfinite(move[moves]).all() or not np.isnan(move[~moves]).all():
        raise ValueError("recorded movement destinations disagree with the native legal mask")
    a = g["exec"]
    if (not np.array_equal(a, g["base"]) or a.dtype.kind not in "iu" or g["base"].dtype.kind not in "iu"
            or (a < 0).any() or (a > 10).any()):
        raise ValueError("demonstration must contain identical integer executed and G commands")
    if not np.take_along_axis(legal, a[..., None], axis=-1).all():
        raise ValueError("recorded G action is illegal")
    own, enemy = g["ally"], g["enemy"]
    if (not np.isin(own[..., 6], [0, 1]).all() or not np.isin(enemy[..., 5], [0, 1]).all()
            or not np.isfinite(own).all() or not np.isfinite(enemy).all()):
        raise ValueError("invalid demonstration public unit fields")
    visible = enemy[..., 5].astype(bool)
    alive = own[:, :, 6].astype(bool)
    if (not np.array_equal(legal[..., 0], ~alive) or not legal[alive, 1].all()
            or legal[~alive, 1:].any()):
        raise ValueError("native mask disagrees with liveness or stop/noop availability")
    present = alive[..., None] & visible[:, None, :]
    if enemy[~visible].any() or flags[~present].any():
        raise ValueError("unexpected enemy data outside public visibility or for a dead observer")
    if str(g["outcome"]) not in ("win", "loss", "draw", "timeout"):
        raise ValueError("unknown demonstration outcome")


def encode_game(g, source, input_keys):
    """Map only pre-command public measurements into the exact deployed stateful encoder."""
    _validate_game(g, source)
    builder = FeatureBuilder()
    frames = []
    for t, commands in enumerate(g["exec"]):
        # Recover public adapter precision from the float32 storage format.
        allies = {f"u{i}": [int(u[0]), [round(float(u[1]), 3), round(float(u[2]), 3)],
                              round(float(u[3]), 2), round(float(u[4]), 2),
                              None if u[5] < 0 else round(float(u[5]), 2)]
                  for i, u in enumerate(g["ally"][t]) if u[6]}
        enemies = {f"e{i}": [int(u[0]), [round(float(u[1]), 3), round(float(u[2]), 3)],
                              round(float(u[3]), 2), round(float(u[4]), 2)]
                   for i, u in enumerate(g["enemy"][t]) if u[5]}
        row = dict(step=t + 1, allies=allies, visible_enemies=enemies, masks=g["legal"][t])
        frames.append(builder.build(row, g["base"][t]))
        builder.commit(commands)
    out = {k: np.stack([f[k] for f in frames]) for k in input_keys}
    out["teacher_actions"] = g["exec"].astype(np.int64)
    out["win_target"] = np.full(source.steps, float(str(g["outcome"]) == "win"), np.float32)
    return out


def _cache_id(source):
    return dict(schema=source.schema, shard=source.digest, seed=source.seed, opening=source.opening,
                steps=source.steps, manifest=MANIFEST_HASH[source.subset], teacher=source.teacher)


def _array_digest(arrays):
    h = hashlib.sha256()
    for k, v in sorted(arrays.items()):
        h.update(json.dumps([k, str(v.dtype), v.shape]).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def read_cached(source):
    with np.load(source.cache, allow_pickle=False) as z:
        meta = json.loads(str(z["cache_meta"].item()))
        out = {k: z[k] for k in z.files if k != "cache_meta"}
    if meta.get("source") != _cache_id(source) or meta.get("arrays") != _array_digest(out):
        raise ValueError(f"feature cache identity or digest mismatch: {source.cache}")
    return out


def _store_cache(source, out):
    meta = dict(source=_cache_id(source), arrays=_array_digest(out))
    source.cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=source.cache.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            np.savez_compressed(tmp, **out, cache_meta=np.array(json.dumps(meta)))
            tmp.flush()
            os.replace(tmp.name, source.cache)
        finally:
            tmp_path.unlink(missing_ok=True)


def cached_game(source, input_keys):
    """Repair a missing or corrupt cache from the verified source; never use its damaged arrays."""
    try:
        return read_cached(source)
    except (ValueError, EOFError, FileNotFoundError, KeyError, BadZipFile):
        if sha256(source.path) != source.digest:
            raise ValueError(f"cannot repair from changed demonstration shard: {source.path}")
        for game in reader.games(source.subset, seeds={int(source.seed)}):
            out = encode_game(game, source, input_keys)
            _store_cache(source, out)
            return out
        raise ValueError(f"missing demonstration {source.seed} in {source.subset}")


def prepare_gdemo(episodes, input_keys):
    """Stream each needed subset once. Only one raw shard and one encoded game stay resident."""
    for subset in MANIFEST_HASH:
        selected = {int(ep.seed): ep for ep in episodes if isinstance(ep, DemoEpisode) and ep.subset == subset}
        missing = {seed: ep for seed, ep in selected.items() if not ep.cache.is_file()}
        if not missing:
            continue
        verified_shards = set()
        for game in reader.games(subset, seeds=set(missing)):
            source = missing.pop(int(game["seed"]))
            if source.path not in verified_shards:
                if sha256(source.path) != source.digest:
                    raise ValueError(f"demonstration shard changed after indexing: {source.path}")
                verified_shards.add(source.path)
            out = encode_game(game, source, input_keys)
            _store_cache(source, out)
            if not missing:
                break
        if missing:
            raise ValueError(f"missing {len(missing)} indexed demonstrations in {subset}")
