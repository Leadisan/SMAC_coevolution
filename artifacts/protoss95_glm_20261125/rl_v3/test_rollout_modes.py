"""Combat ownership, recurrent continuation and manifest-sliced collection tests."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from .paths import configure_runtime
configure_runtime()

import numpy as np
import torch

from .baseline import G_ARM_SHA256, HERE, ROOT, STUDY
from .data import content_hash, shard_files
from .model import ActorCritic, Config, export_numpy
from .numpy_inference import NumpyPolicy
from .ppo_train import load_rollout, replay_check, joint_statistics
from .rollout import (LearningTeam, manifest_sampling_seeds, select_manifest, write_shard,
                      main as collect)
from .test_features import trace_row, payload_from


class PhaseG:
    def __init__(self):
        self.snapshot, self.telemetry = {}, {}

    def act(self, payload, base_actions):
        step = 200 - payload['state']['steps_remaining']
        # A later contradictory phase must not hand a latched controller back.
        self.telemetry = {'phase': 'combat' if step == 2 else 'muster'}
        return list(base_actions)


class CounterPolicy:
    def step(self, batch, hidden=None, critic_hidden=None):
        h = np.zeros((1,5,2),np.float32) if hidden is None else hidden.copy()
        c = np.zeros((1,2),np.float32) if critic_hidden is None else critic_hidden.copy()
        h += 1
        c += 2
        logits = np.where(batch['legal'], 0., -1e9).astype(np.float32)
        logits[...,4] = np.where(batch['legal'][...,4], 10., -1e9)
        return dict(logits=logits, final_hidden=h, final_critic_hidden=c,
                    values=c[:,0], termination_logits=np.zeros(1,np.float32))


def team_with(policy, seed=11, greedy=False):
    with patch('rl_v3.rollout.FrozenG', PhaseG), patch('rl_v3.rollout.assert_clean_g'):
        return LearningTeam(policy, 'combat_after_muster', sample_seed=seed, greedy=greedy)


def validation_api():
    # Pure validation imports only JSON/NumPy; no native process is started.
    sys.path.insert(0, str(ROOT / 'SMAC_skills/sc2_skill_adapter'))
    from bridge.scenarios import validate_manifest
    from bridge.config import digest
    return validate_manifest, digest


class RolloutModeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=HERE/'runs')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def test_muster_is_exact_G_and_both_memories_advance_before_latched_takeover(self):
        team = team_with(CounterPolicy(), greedy=True)
        base = [9,1,0,0,0]
        for t in range(4):
            action = team.act(payload_from(trace_row(t+1)), base)
            record = team.records[-1]
            if t < 2:
                self.assertEqual(action, base)
                self.assertFalse(record['control_mask'].any())
                self.assertEqual(record['old_log_prob'], 0.)
            else:
                self.assertEqual(action, [4,4,0,0,0])
                np.testing.assert_array_equal(record['control_mask'], record['alive'])
            self.assertEqual(bool(record['combat_started']), t >= 2)
            np.testing.assert_array_equal(team.hidden, np.full((1,5,2), t+1))
            np.testing.assert_array_equal(team.critic_hidden, np.full((1,2), 2*(t+1)))
        self.assertEqual(team.combat_start_step, 2)
        self.assertEqual(str(team.records[3]['g_phase']), 'muster')
        actor, critic = team.hidden.copy(), team.critic_hidden.copy()
        _, value = team.final_observation(payload_from(trace_row(5)), base, bootstrap=True)
        self.assertEqual(value, 10.)
        np.testing.assert_array_equal(team.hidden, actor)
        np.testing.assert_array_equal(team.critic_hidden, critic)
        self.assertEqual(len(team.records), 4)

    def test_combat_recurrent_ppo_replay_and_phase_validation(self):
        torch.manual_seed(31)
        model = ActorCritic(Config(hidden_dim=8))
        weights = self.folder/'policy.npz'
        export_numpy(model, weights)
        team = team_with(NumpyPolicy.load(weights))
        base = [9,1,0,0,0]
        for t in range(5):
            team.act(payload_from(trace_row(t+1)), base)
        final, _ = team.final_observation(payload_from(trace_row(6)), base)
        team.records[-1]['terminated'] = np.bool_(True)
        team.records[-1]['rewards'] = np.float32(1.)
        digest = content_hash(weights)
        meta = dict(purpose='training',sampling='categorical_temperature_1',model_sha256=digest,
                    mode='combat_after_muster',outcome='win',initial_state_sha256='combat_fixture',
                    sample_seed=11,sc2_seed=974403,g_arm_sha256=G_ARM_SHA256,combat_start_step=2)
        path = self.folder/'episode.npz'
        write_shard(path,team,meta,final,0.)
        ep,_ = load_rollout(shard_files([path])[0],digest,1.,.95)
        evidence = replay_check(model,[ep],1,'cpu')
        self.assertLess(evidence['max_joint_logp_error'],1e-4)
        self.assertLess(evidence['max_value_error'],1e-4)
        from .data import tensor_batch
        batch = tensor_batch([ep],'cpu')
        logp,_,active = joint_statistics(model(batch),batch)
        self.assertEqual(active.tolist(),[[False,False,True,True,True]])
        self.assertEqual(logp[0,:2].tolist(),[0.,0.])
        with np.load(path) as data:
            damaged = {k:data[k] for k in data.files}
        damaged['combat_started'][1] = True
        np.savez_compressed(path,**damaged)
        with self.assertRaisesRegex(ValueError,'takeover'):
            load_rollout(shard_files([path])[0],digest,1.,.95)
        print('Combat-after-muster recurrent replay',evidence,flush=True)

    def test_unknown_phase_fails_before_takeover(self):
        team = team_with(CounterPolicy())
        team.baseline.act = lambda payload, commands: commands
        with self.assertRaisesRegex(ValueError,'recognized public phase'):
            team.act(payload_from(trace_row(1)),[9,1,0,0,0])

    def test_external_manifest_hash_range_identity_and_partition_stable_seeds(self):
        validate,digest = validation_api()
        source = STUDY/'trials/manifests/dev1.json'
        manifest,positions,provenance = select_manifest(source,validate,3,2)
        self.assertEqual(positions,[3,4])
        self.assertEqual(provenance['episode_indices'],[3,4])
        self.assertEqual(provenance['manifest_sha256'],manifest['sha256'])
        self.assertEqual(provenance['file_sha256'],content_hash(source))
        self.assertEqual(select_manifest(source,validate,199)[1],[199])
        for start,count in ((-1,1),(200,1),(199,2),(0,0),(0,-1)):
            with self.assertRaises(ValueError):
                select_manifest(source,validate,start,count)
        invalid = deepcopy(manifest)
        invalid['episodes'][1]['sc2_seed'] = invalid['episodes'][0]['sc2_seed']
        invalid['sha256'] = digest({k:v for k,v in invalid.items() if k != 'sha256'})
        path = self.folder/'duplicate.json'
        path.write_text(json.dumps(invalid))
        with self.assertRaisesRegex(ValueError,'seeds'):
            select_manifest(path,validate)
        invalid['sha256'] = 'broken'
        path.write_text(json.dumps(invalid))
        with self.assertRaisesRegex(ValueError,'hash'):
            select_manifest(path,validate)
        whole = [manifest_sampling_seeds(19,i,2) for i in range(8)]
        self.assertEqual(whole[3:5],[manifest_sampling_seeds(19,i,2) for i in positions])
        self.assertTrue(all(x[0] != x[1] for x in whole))

    def test_manifest_cli_drives_exact_source_slice(self):
        validate,_ = validation_api()
        source = STUDY/'trials/manifests/dev1.json'
        calls = []
        def episode(scene,env,folder,*args,**kw):
            calls.append((scene,kw))
            return dict(metadata={'initial_state_sha256':scene['sha256']},
                        episode={'outcome':'loss'},actions_sha256=str(args[3]))
        for start,count in ((3,2),(4,1)):
            output = self.folder/f'collect{start}'
            argv = ['rollout.py','--baseline','--manifest',str(source),'--start',str(start),
                    '--count',str(count),'--output',str(output),'--group-size','2','--sample-seed','17']
            runtime = (None,None,None,None,validate)
            with patch.object(sys,'argv',argv), patch('rl_v3.rollout.native_runtime',return_value=runtime), \
                    patch('rl_v3.rollout.verify_g',return_value={}), patch('rl_v3.rollout.run_episode',side_effect=episode):
                collect()
            self.assertEqual(json.loads((output/'collection.json').read_text())['groups'],count)
        self.assertEqual([c[0]['index'] for c in calls],[3,3,4,4,4,4])
        for scene,kw in calls:
            self.assertEqual(kw['manifest_source']['position'],scene['index'])
            self.assertEqual(kw['manifest_source']['episode_index'],scene['index'])
            self.assertEqual(kw['group_id'],scene['index'])
        first = json.loads((self.folder/'collect3/groups.json').read_text())[1]
        second = json.loads((self.folder/'collect4/groups.json').read_text())[0]
        self.assertEqual(first['sample_seeds'],second['sample_seeds'])


if __name__ == '__main__':
    unittest.main()
