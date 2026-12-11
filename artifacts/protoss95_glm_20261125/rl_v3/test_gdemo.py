"""Small frozen, real G demonstrations and deliberately malformed copies."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .data import (INPUT_KEYS, EpisodeFile, ImitationData, assert_development_source, development_split,
                   read_inputs, tensor_batch)
from .gdemo_data import DEFAULT_CACHE, STUDY, cached_game, encode_game, gdemo_files, prepare_gdemo, read_cached, reader


class GDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = TemporaryDirectory(dir=DEFAULT_CACHE.parent)
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.index = gdemo_files(["nat", "hard"], Path(cls.temporary.name))
        cls.example = {s: next(ep for ep in cls.index if ep.subset == s) for s in ("nat", "hard")}
        cls.game = {s: next(reader.games(s, seeds={int(ep.seed)})) for s, ep in cls.example.items()}

    def test_manifest_identity_split_and_flags(self):
        self.assertEqual(len(self.index), 8000)
        self.assertEqual(len({ep.seed for ep in self.index}), 8000)
        train, dev = development_split(self.index, .2, 19)
        for key in ("seed", "opening"):
            self.assertFalse({getattr(e, key) for e in train} & {getattr(e, key) for e in dev})
        for subset, ep in self.example.items():
            g = self.game[subset]
            data = encode_game(g, ep, INPUT_KEYS)
            np.testing.assert_array_equal(data["teacher_actions"], g["exec"])
            np.testing.assert_array_equal(data["alive"], g["ally"][..., 6])
            np.testing.assert_array_equal(data["enemy_mask"], g["enemy"][..., 5])
            self.assertFalse(data["enemy_roles"].any())
            self.assertFalse(data["protected_mask"].any())
            hidden = dict(g, phase=np.full_like(g["phase"], 99), spawn_enemy=np.zeros((5, 2)))
            replay = encode_game(hidden, ep, INPUT_KEYS)
            for key in data:
                np.testing.assert_array_equal(replay[key], data[key], err_msg=key)
        with self.assertRaises(ValueError):
            gdemo_files(["final4"])

    def test_mixed_identity_and_renamed_formal_opening(self):
        demo = self.example["nat"]
        legacy = EpisodeFile(Path("archived"), "native-initial-digest", "different-seed", "", "",
                             scenario=demo.opening)
        a, b = development_split([demo, legacy, self.example["hard"]], .5, 7)
        self.assertEqual(legacy in a, demo in a)
        self.assertEqual(legacy in b, demo in b)
        official = json.loads((STUDY / "trials/manifests/test1.json").read_text())["episodes"][0]
        with self.assertRaisesRegex(ValueError, "formal opening"):
            assert_development_source(Path("renamed/collected.npz"), "training", official["sc2_seed"])
        with self.assertRaisesRegex(ValueError, "formal opening"):
            assert_development_source(Path("renamed/collected.npz"), "", scenario=official["sha256"])

    def test_corruption_is_detected_before_learning(self):
        g, ep = self.game["nat"], self.example["nat"]
        for key, modify in (
                ("base", lambda a: a.__setitem__((0, 0), (a[0, 0] + 1) % 11)),
                ("flags", lambda a: a.__setitem__((0, 0, 0), a[0, 0, 0] ^ 4)),
                ("move", lambda a: a.__setitem__((0, 0, 0, 0), np.nan)),
                ("beat", lambda a: a.__setitem__(0, 1))):
            with self.subTest(key=key):
                value = g[key].copy()
                modify(value)
                with self.assertRaises(ValueError):
                    encode_game(dict(g, **{key: value}), ep, INPUT_KEYS)
        illegal = g["exec"].copy()
        illegal[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "illegal"):
            encode_game(dict(g, base=illegal, exec=illegal), ep, INPUT_KEYS)
        with self.assertRaisesRegex(ValueError, "manifest"):
            encode_game(g, replace(ep, opening="wrong"), INPUT_KEYS)

    def test_cache_reuse_integrity_and_legacy_roles(self):
        selected = list(self.example.values())
        prepare_gdemo(selected, INPUT_KEYS)
        with patch.object(reader, "games", side_effect=AssertionError("redundant subset read")):
            prepare_gdemo(selected, INPUT_KEYS)
        ds = ImitationData(selected)
        batch = tensor_batch([ds[0], ds[1]], "cpu")
        self.assertEqual(int(batch["valid"].sum()), sum(ep.steps for ep in selected))
        old = {k: v for k, v in ds[0].items() if k not in ("enemy_roles", "protected_mask")}
        loaded = read_inputs(old)
        self.assertFalse(loaded["protected_mask"].any())
        self.assertFalse(loaded["enemy_roles"].any())
        # Change an array while retaining the old source/schema declaration and array digest.
        ep = selected[0]
        bad = Path(self.temporary.name) / "tampered.npz"
        with np.load(ep.cache, allow_pickle=False) as z:
            altered = {k: z[k] for k in z.files}
        self.assertEqual(json.loads(str(altered["cache_meta"].item()))["source"]["shard"], ep.digest)
        altered["allies"][0, 0, 0] += 1
        np.savez_compressed(bad, **altered)
        with self.assertRaisesRegex(ValueError, "digest"):
            read_cached(replace(ep, cache=bad))
        repaired = cached_game(replace(ep, cache=bad), INPUT_KEYS)
        np.testing.assert_array_equal(repaired["allies"], ds[0]["allies"])
        np.testing.assert_array_equal(read_cached(replace(ep, cache=bad))["allies"], ds[0]["allies"])


if __name__ == "__main__":
    unittest.main()
