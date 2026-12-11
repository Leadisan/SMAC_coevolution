"""Whole-episode data and checkpoints for rl_v3. Importing this module does not launch SC2."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

if __package__:
    from .paths import configure_runtime, output_path
else:
    from paths import configure_runtime, output_path
configure_runtime()

import numpy as np
import torch

if __package__:
    from .baseline import G_ARM_SHA256, STUDY
    from .features import FeatureBuilder
    from .model import model_from_config, export_numpy, upgrade_state_dict
    from .gdemo_data import DemoEpisode, cached_game, gdemo_files, prepare_gdemo
else:
    from baseline import G_ARM_SHA256, STUDY
    from features import FeatureBuilder
    from model import model_from_config, export_numpy, upgrade_state_dict
    from gdemo_data import DemoEpisode, cached_game, gdemo_files, prepare_gdemo


INPUT_KEYS = ("allies", "enemies", "summary", "global", "legal", "alive",
              "enemy_mask", "reset", "valid", "roles", "prev_exec_action", "prev_base_action",
              "enemy_roles", "protected_mask", "self_geometry", "ally_edges", "enemy_edges")
GEOMETRY_KEYS = ("self_geometry", "ally_edges", "enemy_edges")
PPO_KEYS = ("actions", "control_mask", "old_log_prob", "old_values", "rewards",
            "terminated", "truncated", "termination_action", "termination_mask")
FORMAL_PANEL = re.compile(r"^(?:(?:test|big)\d+|final.*|formal.*|[tz]_formal.*)$", re.I)


def content_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _stream_hash(stream)


def _stream_hash(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _formal_openings():
    seeds, scenarios = set(), set()
    for path in (STUDY.parent / "tz90_20261129/manifests").glob("*formal*.json"):
        for ep in json.loads(path.read_text())["episodes"]:
            seeds.add(str(ep["sc2_seed"]))
            scenarios.add(ep["sha256"])
    for path in (STUDY / "trials/manifests").glob("*.json"):
        if FORMAL_PANEL.fullmatch(path.stem):
            for ep in json.loads(path.read_text())["episodes"]:
                seeds.add(str(ep["sc2_seed"]))
                scenarios.add(ep["sha256"])
    return seeds, scenarios


def assert_development_source(path, panel, seed=None, scenario=None):
    if any(FORMAL_PANEL.fullmatch(s) for s in (*path.parts, *path.resolve().parts, str(panel))):
        raise ValueError(f"formal panel in training data: {path}")
    seeds, scenarios = _formal_openings()
    if (seed is not None and str(seed) in seeds) or (scenario and scenario in scenarios):
        raise ValueError(f"formal opening in training data: {path} {seed}")


@dataclass(frozen=True)
class EpisodeFile:
    path: Path
    opening: str
    seed: str
    digest: str
    teacher: str
    steps: int | None = None
    scenario: str = ""


def trace_files(roots):
    episodes = []
    for root in map(Path, roots):
        for marker in sorted(root.glob("*/complete.json")):
            attempt = json.loads(marker.read_text())["attempt"]
            folder = marker.parent / str(attempt)
            record = json.loads((folder / "result.json").read_text())
            path = folder / "trace.jsonl.gz"
            ep = record["episode"]
            scenario = ep.get("scenario_sha256", "")
            assert_development_source(path, record["split"], ep["sc2_seed"], scenario)
            if not ep["complete"] or record["arm"] != root.name or record["arm_sha"] != G_ARM_SHA256:
                raise ValueError(f"inconsistent episode/arm in {folder}")
            episodes.append(EpisodeFile(path.resolve(), ep["initial_state_sha256"], str(ep["sc2_seed"]),
                                        record["trace_sha"], record["arm_sha"], ep["steps"], scenario))
    return episodes


def shard_files(paths, race='protoss'):
    episodes = []
    for path in map(Path, paths):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"].item()))
        scenario = str(meta.get("scenario_sha256") or "")
        assert_development_source(path, meta.get("panel", ""), meta.get("sc2_seed"), scenario)
        if (meta.get("purpose") != "training" or meta.get("race", "protoss") != race
                or (race == "protoss" and meta.get("g_arm_sha256") != G_ARM_SHA256)
                or (race == "zerg" and not re.fullmatch(r"[0-9a-f]{64}", str(meta.get("expert_sha256", ""))))):
            raise ValueError(f"expected training-purpose shard with frozen G: {path}")
        opening = str(meta.get("initial_state_sha256") or meta.get("opening") or "")
        seed = str(meta.get("sc2_seed", ""))
        if not opening and not seed:
            raise ValueError(f"missing opening and sc2_seed in {path}")
        teacher = str(meta.get("g_arm_sha256", meta.get("expert_sha256", "")))
        episodes.append(EpisodeFile(path.resolve(), opening, seed, content_hash(path), teacher, scenario=scenario))
    return episodes


def discover_shards(sources):
    paths = []
    for p in map(Path, sources):
        if p.is_dir():
            episodes = sorted(p.rglob("episode.npz"))
            paths.extend(episodes if episodes else sorted(p.glob("*.npz")))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(p)
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("duplicate rollout shard path")
    return paths


def development_split(episodes, fraction, seed):
    """Link complete episodes by native opening digest, scenario digest and seed transitively."""
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    parent = list(range(len(episodes)))
    identities = {}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, ep in enumerate(episodes):
        scenario = ep.opening if isinstance(ep, DemoEpisode) else ep.scenario
        if isinstance(ep, DemoEpisode):
            # A G-demo carries scenario SHA only; a native trace may carry both.
            native = ""
            assert_development_source(ep.path, ep.subset, ep.seed, scenario)
        else:
            native = ep.opening
        for field, value in (("opening", native), ("scenario", scenario), ("seed", ep.seed)):
            if value:
                other = identities.setdefault((field, value), i)
                parent[root(i)] = root(other)
    groups = defaultdict(list)
    for i, ep in enumerate(episodes):
        groups[root(i)].append(ep)
    keys = sorted(groups, key=lambda i: min((x.opening, x.seed, str(x.path)) for x in groups[i]))
    if len(keys) < 2:
        raise ValueError("BC requires at least two independent openings")
    keys = np.random.default_rng(seed).permutation(keys).tolist()
    k = min(len(keys) - 1, max(1, round(len(keys) * fraction)))
    return ([ep for j in keys[k:] for ep in groups[j]], [ep for j in keys[:k] for ep in groups[j]])


def describe_dataset(items):
    records = sorted((str(ep.path), ep.opening, getattr(ep, "scenario", ""), ep.seed, ep.digest, ep.teacher)
                     for ep in items)
    digest = hashlib.sha256(json.dumps(records, ensure_ascii=False).encode()).hexdigest()
    return {"episodes": len(items), "fingerprint": digest, "teachers": sorted({ep.teacher for ep in items})}


def tensor_batch(episodes, device):
    if not episodes:
        raise ValueError("empty episode batch")
    episodes = [with_role_defaults(ep) for ep in episodes]
    lengths = [len(ep["valid"]) for ep in episodes]
    steps = max(lengths)
    keys = episodes[0].keys()
    batch = {}
    for key in keys:
        first = np.asarray(episodes[0][key])
        pad = np.zeros((len(episodes), steps, *first.shape[1:]), dtype=first.dtype)
        for i, ep in enumerate(episodes):
            pad[i, :lengths[i]] = ep[key]
        batch[key] = torch.as_tensor(pad, device=device)
    return batch


def with_role_defaults(ep):
    """Recover new public geometry from old encoded observations, never from teacher actions."""
    if all(k in ep for k in ("enemy_roles", "protected_mask", *GEOMETRY_KEYS)):
        return ep
    out = dict(ep)
    shape = np.asarray(ep["alive"]).shape
    if "enemy_roles" not in out:
        out["enemy_roles"] = np.zeros(shape, dtype=np.int64)
    if "protected_mask" not in out:
        out["protected_mask"] = np.zeros(shape, dtype=bool)
    if not all(k in out for k in GEOMETRY_KEYS):
        if __package__:
            from .features import geometry_features
        else:
            from features import geometry_features
        out.update(geometry_features(out))
    return out


def read_inputs(source):
    return with_role_defaults({k: source[k] for k in INPUT_KEYS
                               if k not in ("enemy_roles", "protected_mask", *GEOMETRY_KEYS) or k in source})


def validate_actions(x, key):
    a = x[key]
    t = len(x["valid"])
    if t == 0 or a.shape != (t, 5) or a.dtype.kind not in "iu" or (a < 0).any() or (a >= 11).any():
        raise ValueError(f"malformed {key}")
    if x["legal"].shape != (t, 5, 11) or x["alive"].shape != (t, 5):
        raise ValueError("invalid action mask or alive shape")
    if not x["valid"].all() or not np.isfinite(a).all():
        raise ValueError("each shard must contain one unpadded episode")
    if not np.take_along_axis(x["legal"], a[..., None], axis=-1).all() or np.any((~x["alive"]) & (a != 0)):
        raise ValueError(f"illegal {key} or non-noop for a dead unit")


class ImitationData(torch.utils.data.Dataset):
    def __init__(self, episodes):
        self.episodes = episodes

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        source = self.episodes[idx]
        if isinstance(source, DemoEpisode):
            out = cached_game(source, INPUT_KEYS)
        elif source.path.suffix == ".npz":
            if content_hash(source.path) != source.digest:
                raise ValueError(f"rollout shard changed after indexing: {source.path}")
            with np.load(source.path, allow_pickle=False) as d:
                out = read_inputs(d)
                out["teacher_actions"] = d["base_action"]
                meta = json.loads(str(d["metadata_json"].item()))
                native_g = (not d["control_mask"].any() and d["terminated"][-1]
                            and np.array_equal(d["actions"], d["base_action"]))
                target = float(meta["outcome"] == "win") if native_g else np.nan
                out["win_target"] = np.full(len(out["valid"]), target, np.float32)
        else:
            # Native result trace_sha covers compressed bytes. One sequential read preserves history.
            if content_hash(source.path) != source.digest:
                raise ValueError(f"trace hash changed: {source.path}")
            builder = FeatureBuilder()
            features, actions = [], []
            with gzip.open(source.path, "rt") as stream:
                for line in stream:
                    row = json.loads(line)
                    a = np.asarray(row["actions"], dtype=np.int64)
                    features.append(builder.build(row, a))
                    actions.append(a)
                    builder.commit(a)
            if not features or len(features) != source.steps:
                raise ValueError(f"length mismatch: {source.path}")
            out = {k: np.stack([f[k] for f in features]) for k in INPUT_KEYS}
            out["teacher_actions"] = np.stack(actions)
            result = json.loads(source.path.with_name("result.json").read_text())
            out["win_target"] = np.full(len(actions), float(result["episode"]["outcome"] == "win"), np.float32)
        validate_actions(out, "teacher_actions")
        return out


def save_checkpoint(model, path, training, optimizer=None):
    """Publish one immutable checkpoint+inference snapshot; the .pt references the .npz by hash."""
    path = output_path(path)
    if path.suffix != ".pt":
        raise ValueError("checkpoint path must end in .pt")
    np_path = path.with_suffix(".npz")
    if path.exists() or np_path.exists():
        raise FileExistsError(f"output already exists: {path} or {np_path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    export_numpy(model, np_path)
    payload = dict(config=asdict(model.config), state_dict=model.state_dict(), training=training,
                   numpy_sha256=content_hash(np_path))
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
            temporary = fp.name
            torch.save(payload, fp)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return np_path


def load_checkpoint(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    config = dict(saved["config"])
    source_version = config.get("schema_version", 1)
    model = model_from_config(config).to(device)
    model.load_state_dict(upgrade_state_dict(saved["state_dict"], source_version))
    return model, saved
