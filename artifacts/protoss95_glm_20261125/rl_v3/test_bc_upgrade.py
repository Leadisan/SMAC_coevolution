"""Small real-demo + on-policy-history DAgger resume; no environment launches."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .paths import configure_runtime
configure_runtime()

import numpy as np
import torch

from .baseline import G_ARM_SHA256, HERE
from .bc_train import imitation_loss, main as train_bc
from .data import (INPUT_KEYS, ImitationData, content_hash, load_checkpoint, read_inputs,
                   save_checkpoint, shard_files, tensor_batch)
from .features import FeatureBuilder
from .gdemo_data import gdemo_files
from .model import ActorCritic, Config
from .numpy_inference import NumpyPolicy
from .test_features import trace_row


def dagger_shard(folder, seed):
    """Teacher labels are G proposals at student-visited states, not student commands."""
    path = folder / f'dagger_{seed}.npz'
    builder = FeatureBuilder()
    records = []
    for t in range(4):
        row = trace_row(t+1)
        row['allies']['u0'][1] = [7.+.2*t, 8.]
        base = np.array([9,1,0,0,0], np.int64)
        actual = np.array([4 if t % 2 == 0 else 2,1,0,0,0], np.int64)
        feat = builder.build(row, base)
        builder.commit(actual)
        records.append(dict(**feat, actions=actual, control_mask=feat['alive'], terminated=np.bool_(t==3)))
    meta = dict(purpose='training', g_arm_sha256=G_ARM_SHA256, initial_state_sha256=f'dagger-{seed}',
                sc2_seed=seed, scenario_sha256=f'dagger-scenario-{seed}', outcome='win')
    arrays = {k: np.stack([r[k] for r in records]) for k in records[0]}
    # Exercise reconstructed geometry for old DAgger shards too.
    for key in ('self_geometry','ally_edges','enemy_edges'):
        arrays.pop(key)
    np.savez_compressed(path, **arrays, metadata_json=np.asarray(json.dumps(meta)))
    return path


class BCUpgradeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'runs')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_move_weight_changes_only_relative_loss_and_gradient(self):
        logits = torch.randn(3, 11, requires_grad=True)
        labels = torch.tensor([2,9,1])
        ordinary, ordinary_nll = imitation_loss(logits, labels)
        torch.testing.assert_close(ordinary, torch.nn.functional.cross_entropy(logits, labels))
        weighted, weighted_nll = imitation_loss(logits, labels, 3.)
        torch.testing.assert_close(weighted_nll, ordinary_nll)
        losses = torch.nn.functional.cross_entropy(logits, labels, reduction='none')
        torch.testing.assert_close(weighted, (3*losses[0]+losses[1]+losses[2])/5)
        base_grad, = torch.autograd.grad(ordinary, logits, retain_graph=True)
        move_grad, = torch.autograd.grad(weighted, logits)
        torch.testing.assert_close(move_grad[0], base_grad[0]*1.8)
        torch.testing.assert_close(move_grad[1:], base_grad[1:]*.6)

    def test_mixed_real_gdemo_dagger_resume_best_and_cosine(self):
        index = gdemo_files(['nat','hard'], self.root / 'cache')
        selected = [next(e for e in index if e.subset == s) for s in ('nat','hard')]
        shards = self.root / 'shards'
        shards.mkdir()
        paths = [dagger_shard(shards, s) for s in (918000001,918000002)]
        original = ActorCritic(Config(hidden_dim=8))
        initial = self.root / 'initial.pt'
        save_checkpoint(original, initial, {'method':'bc'})
        teacher = ImitationData(shard_files(paths))[0]
        np.testing.assert_array_equal(teacher['teacher_actions'], np.tile([9,1,0,0,0],(4,1)))
        np.testing.assert_array_equal(teacher['prev_exec_action'][1], [4,1,0,0,0])
        self.assertTrue(np.isnan(teacher['win_target']).all())
        self.assertEqual(teacher['ally_edges'].shape,(4,5,5,5))
        self.assertEqual(teacher['enemy_edges'].shape,(4,5,5,8))
        output = self.root / 'mixed/model.pt'
        with patch('rl_v3.bc_train.gdemo_files', return_value=selected) as sources:
            meta = train_bc(['--gdemo-root','nat','--gdemo-root','hard','--shards',str(shards),
                             '--init-checkpoint',str(initial),'--output',str(output),
                             '--cache-dir',str(self.root/'cache'),'--epochs','2','--batch-size','2',
                             '--cosine-lr','--move-weight','2.5','--workers','4'])
        sources.assert_called_once()
        self.assertEqual(meta['train']['episodes']+meta['validation']['episodes'],4)
        self.assertEqual(meta['parent_checkpoint_sha256'], content_hash(initial))
        self.assertFalse(meta['optimizer_restored'])
        self.assertEqual(meta['model_schema'],original.config.schema_version)
        self.assertAlmostEqual(meta['history'][1]['lr'],meta['history'][0]['lr']/2)
        final, saved = load_checkpoint(output)
        best_path = output.with_name('model_best.pt')
        best, best_saved = load_checkpoint(best_path)
        chosen = min(meta['history'],key=lambda r:(r['validation']['nll'],-r['validation']['joint_action_accuracy']))
        self.assertEqual(meta['best_epoch'], chosen['epoch'])
        self.assertEqual(best_saved['training']['selected_epoch'], chosen['epoch'])
        self.assertTrue(any(not torch.equal(v,original.state_dict()[k]) for k,v in final.state_dict().items()))
        batch = tensor_batch([teacher],'cpu')
        with torch.no_grad():
            pred = best(batch)
        np_policy = NumpyPolicy.load(best_path.with_suffix('.npz'))
        hidden = critic_hidden = None
        for t in range(4):
            frame = {k: teacher[k][None,t] for k in INPUT_KEYS}
            result = np_policy.step(frame, hidden, critic_hidden=critic_hidden)
            hidden, critic_hidden = result['final_hidden'],result.get('final_critic_hidden')
            np.testing.assert_allclose(result['logits'],pred['logits'][:,t].numpy(),atol=1e-5,rtol=0)
            np.testing.assert_allclose(result['values'],pred['values'][:,t].numpy(),atol=1e-5,rtol=0)
        # Warm restart uses the chosen checkpoint's architecture and weights; a new optimizer is explicit.
        resumed = self.root / 'resume/model.pt'
        meta2 = train_bc(['--shards',str(shards),'--init-checkpoint',str(best_path),'--output',str(resumed),
                          '--epochs','1','--batch-size','1'])
        self.assertEqual(meta2['parent_checkpoint_sha256'],content_hash(best_path))
        self.assertEqual(meta2['model_schema'],best.config.schema_version)

    def test_legacy_resume_preserves_architecture(self):
        from .legacy_model import ActorCritic as LegacyModel, Config as LegacyConfig
        old = LegacyModel(LegacyConfig(hidden_dim=8))
        initial = self.root / 'old.pt'
        save_checkpoint(old,initial,{'method':'bc'})
        folder = self.root / 'legacy_shards'
        folder.mkdir()
        dagger_shard(folder,918000003)
        dagger_shard(folder,918000004)
        target = self.root / 'legacy_resume/model.pt'
        report = train_bc(['--shards',str(folder),'--init-checkpoint',str(initial),
                           '--output',str(target),'--epochs','1'])
        resumed,_ = load_checkpoint(target)
        self.assertEqual(report['model_schema'],2)
        self.assertIsInstance(resumed,LegacyModel)
        self.assertTrue(any(not torch.equal(v,old.state_dict()[k]) for k,v in resumed.state_dict().items()))


if __name__ == '__main__':
    unittest.main()
