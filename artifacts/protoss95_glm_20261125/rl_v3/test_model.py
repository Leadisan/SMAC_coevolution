"""Offline invariants of the learned actor, value and portable inference bundle."""
import hashlib
import json
from pathlib import Path
import tempfile

if not __package__:
    from paths import configure_runtime
    configure_runtime()

import numpy as np
import torch

if __package__:
    from .features import ALLY_DIM, ENEMY_DIM, GLOBAL_DIM, SUMMARY_DIM
    from .model import ActorCritic, Config, export_numpy, upgrade_state_dict, model_from_config
    from .numpy_inference import BASE_COLUMNS, NumpyPolicy
else:
    from features import ALLY_DIM, ENEMY_DIM, GLOBAL_DIM, SUMMARY_DIM
    from model import ActorCritic, Config, export_numpy, upgrade_state_dict, model_from_config
    from numpy_inference import BASE_COLUMNS, NumpyPolicy


def _batch():
    rng = np.random.default_rng(82536)
    B, T, N = 2, 6, 5

    def normal(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    b = dict(allies=normal(B,T,N,ALLY_DIM), enemies=normal(B,T,N,ENEMY_DIM),
             summary=normal(B,T,N,SUMMARY_DIM), legal=rng.random((B,T,N,11)) < .7,
             alive=np.ones((B,T,N), bool), enemy_mask=np.ones((B,T,N), bool),
             reset=np.zeros((B,T,N), bool), valid=np.ones((B,T), bool),
             roles=rng.integers(0, 3, (B,T,N)), prev_base_action=rng.integers(1, 11, (B,T,N)),
             prev_exec_action=rng.integers(1, 11, (B,T,N)))
    b['global'] = normal(B,T,GLOBAL_DIM)
    b['self_geometry'] = normal(B,T,N,13)
    b['ally_edges'] = normal(B,T,N,N,5)
    b['enemy_edges'] = normal(B,T,N,N,8)
    b['summary'][..., 0] = 1.
    b['reset'][:, 0] = True
    b['reset'][1, 2, 1] = True
    b['alive'][0, 2:, 4] = False
    b['alive'][0, 4, :] = False
    b['reset'][0, 5] = True
    b['enemy_mask'][0, 2:5, 1] = False
    b['enemy_mask'][0, 3] = False
    b['valid'][1, 3:] = False
    b['legal'][..., 0] = ~b['alive']
    b['legal'][..., 1] = b['alive']
    b['enemy_roles'] = np.zeros_like(b['roles'])
    b['enemy_roles'][..., 1] = 1
    b['protected_mask'] = np.zeros_like(b['alive'])
    b['protected_mask'][..., 2] = True
    b['roles'][..., 2] = 2
    b['roles'][1, 1, 2] = 3
    return b


def _torch_input(b):
    return {k: torch.as_tensor(v) for k, v in b.items()}


def _permute(b, allies, foes):
    out = {}
    for name, x in b.items():
        if name in ('global', 'valid'):
            out[name] = x
        elif name == 'ally_edges':
            out[name] = np.take(np.take(x, allies, axis=2), allies, axis=3)
        elif name == 'enemy_edges':
            out[name] = np.take(np.take(x, allies, axis=2), foes, axis=3)
        elif name in ('enemies', 'enemy_mask', 'enemy_roles'):
            out[name] = np.take(x, foes, axis=2)
        else:
            out[name] = np.take(x, allies, axis=2)
    out['legal'] = np.concatenate((out['legal'][..., :6], out['legal'][..., 6:][..., foes]), axis=-1)
    inverse = np.argsort(foes)
    for name in ('prev_base_action', 'prev_exec_action'):
        x = out[name]
        attack = x >= 6
        x[attack] = 6 + inverse[x[attack] - 6]
    return out


def _legacy_check():
    """Read the unchanged v1 bundle and full public episode used for native acceptance."""
    fixtures = Path(__file__).parent / 'test_artifacts' / 'acceptance_20261127'
    bundle = fixtures / 'smoke_weights.npz'
    data = fixtures / 'native' / 'game1' / 'episode.npz'
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == '11ba43558b2f77c743a92cc6878f8604d8f90b6720bd44635a2ce62a4474e39b'
    assert hashlib.sha256(data.read_bytes()).hexdigest() == 'c7eeb0a1980d9957fa4a1bd2dca8de36f4023fcfc0bcc567c48d7c95e8ee2f7f'
    with np.load(bundle, allow_pickle=False) as f:
        meta = json.loads(f['metadata'].item())
        old = {k: torch.as_tensor(f[k]) for k in f.files if k != 'metadata'}
    with np.load(data, allow_pickle=False) as f:
        keys = ('allies', 'enemies', 'summary', 'global', 'enemy_mask', 'alive', 'reset',
                'valid', 'legal', 'roles', 'prev_base_action', 'prev_exec_action')
        b = {k: f[k][None] for k in keys}
    model = model_from_config(dict(meta['config'], schema_version=meta['version']))
    model.load_state_dict(upgrade_state_dict(old, meta['version']))
    policy = NumpyPolicy.load(bundle)
    npout = policy.forward(b)
    with torch.no_grad():
        result = model(_torch_input(b))
    err = max(float(np.max(np.abs(npout[k] - v.numpy()))) for k, v in result.items())
    assert err < 1e-5
    # These values and all 355 greedy actions were captured with the original v1 code.
    np.testing.assert_allclose(npout['values'][0, [0,20,47,70]],
                               [-.04532102, .002339, -.01503963, -.03716431], rtol=0, atol=1e-6)
    np.testing.assert_allclose(npout['termination_logits'][0, [0,20,47,70]],
                               [-.05890932,-.06605142,-.065617,-.05315301], rtol=0, atol=1e-6)
    commands = npout['logits'].argmax(-1).astype('uint8').tobytes()
    assert hashlib.sha256(commands).hexdigest() == 'e11209ffc85862c5116d1d4b626ea009a231a40536164d2fde62cfe8345facb8'
    b['enemy_roles'] = np.zeros_like(b['roles'])
    b['protected_mask'] = np.zeros_like(b['alive'])
    explicit = policy.forward(b)
    for k in npout:
        np.testing.assert_array_equal(npout[k], explicit[k])
    return err


def run():
    """Raise on any invariant failure; return numerical evidence for the integration suite."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(82536)
        model = ActorCritic(Config(32)).eval()
    b = _batch()
    tb = _torch_input(b)
    with torch.no_grad():
        original = model(tb)
        # Future frames may change completely with no effect on earlier outputs.
        future = {k: v.clone() for k, v in tb.items()}
        for k in ('allies', 'enemies', 'summary', 'global', 'self_geometry', 'ally_edges', 'enemy_edges'):
            future[k][:, 3:] *= -3.
        future['enemy_roles'][:, 3:] = 1 - future['enemy_roles'][:, 3:]
        future['protected_mask'][:, 3:] = ~future['protected_mask'][:, 3:]
        changed = model(future)
        for k in ('values', 'logits', 'hidden', 'critic_hidden', 'termination_logits'):
            assert torch.equal(original[k][:, :3], changed[k][:, :3]), k
        # Shadow expert audit fields, including prior target IDs, never inform the default policy.
        shadow = {k: v.clone() for k, v in tb.items()}
        shadow['base_action'] = torch.zeros_like(shadow['prev_base_action'])
        shadow['prev_base_action'][:] = 9
        shadow['summary'][..., BASE_COLUMNS] = float('nan')
        alternate_expert = model(shadow)
        for k in original:
            assert torch.equal(original[k], alternate_expert[k]), k

        # Include invalid roles and NaNs in all masked entity slots and padded frames.
        dirty = {k: v.clone() for k, v in tb.items()}
        live = tb['alive'] & tb['valid'][..., None]
        visible = tb['enemy_mask'] & tb['valid'][..., None]
        for k in ('allies', 'summary', 'self_geometry'):
            dirty[k][~live] = float('nan')
        dirty['enemies'][~visible] = float('nan')
        dirty['ally_edges'][~(live.unsqueeze(-1) & live.unsqueeze(-2))] = float('nan')
        dirty['enemy_edges'][~(live.unsqueeze(-1) & visible.unsqueeze(-2))] = float('nan')
        dirty['global'][~tb['valid']] = float('nan')
        dirty['roles'][~live] = 99
        dirty['enemy_roles'][~visible] = 99
        dirty['protected_mask'][~live] = True
        dirty['prev_base_action'][~live] = 9999
        dirty['legal'][~live] = ~dirty['legal'][~live]
        dirty['legal'][..., 6:] |= ~visible[:, :, None, :]
        clean = model(dirty, hidden=torch.full((2, 5, 32), float('nan')),
                      critic_hidden=torch.full((2,32), float('nan')))
        for k in original:
            assert torch.equal(original[k], clean[k]), k
        assert torch.all(original['hidden'][~live] == 0.)
        dead_logits = original['logits'][~live]
        assert torch.all(dead_logits[:, 0] == 0.) and torch.all(dead_logits[:, 1:] == -1e9)
        assert original['values'].shape == (2, 6)
        assert torch.all(original['values'][~tb['valid']] == 0.)

        # Permuting the public unit IDs, masks, role bindings and prior target IDs must commute.
        allies = np.array([3, 0, 4, 2, 1])
        enemies = np.array([4, 1, 0, 2, 3])
        perm = model(_torch_input(_permute(b, allies, enemies)))
        expected = original['logits'][:, :, allies]
        expected = torch.cat((expected[..., :6], expected[..., 6:][..., enemies]), -1)
        torch.testing.assert_close(perm['logits'], expected, rtol=0., atol=1e-6)
        for k in ('values', 'critic_hidden', 'final_critic_hidden', 'termination_logits'):
            torch.testing.assert_close(perm[k], original[k], rtol=0., atol=1e-6)
        torch.testing.assert_close(perm['hidden'], original['hidden'][:, :, allies], rtol=0., atol=1e-6)
        for binding in ('enemy_roles', 'protected_mask'):
            rebound = dict(tb)
            rebound[binding] = tb[binding].clone()
            # Switch to a different visible enemy or living ally, with exactly one mark in either input.
            rebound[binding][0, 1] = torch.roll(tb[binding][0, 1], shifts=1)
            alternate = model(rebound)
            for k in ('logits', 'values', 'hidden', 'termination_logits'):
                assert not torch.equal(alternate[k][0, 1], original[k][0, 1]), (binding, k)
        # Previous attacks on two different visible entities must remain distinguishable.
        old_target = {k: v.clone() for k, v in tb.items()}
        old_target['prev_exec_action'][0, 1, 0] = 6
        old_h = model(old_target)['hidden'][0, 1, 0]
        old_target['prev_exec_action'][0, 1, 0] = 7
        assert not torch.equal(old_h, model(old_target)['hidden'][0, 1, 0])

    # New relative geometry changes the policy even when every token is fixed.
    with torch.no_grad():
        for key in ('ally_edges','enemy_edges','self_geometry'):
            modified = {k:v.clone() for k,v in tb.items()}
            modified[key][0,1] *= -1.
            result = model(modified)
            assert not torch.equal(result['logits'][0,1], original['logits'][0,1]), key
            assert not torch.equal(result['values'][0,1], original['values'][0,1]), key
        past = {k:v.clone() for k,v in tb.items()}
        past['allies'][:,0] *= -2.
        remembered = model(past)
        assert not torch.equal(remembered['values'][:,1],original['values'][:,1])
        # Starting a new episode must clear both memories despite old arbitrary carries.
        resumed = model(tb, torch.full((2,5,32),7.), torch.full((2,32),9.))
        for key in original:
            assert torch.equal(resumed[key],original[key]), key

    # A critic update must have no path into actor parameters.
    model(tb)['values'].sum().backward()
    for name, parameter in model.named_parameters():
        if name.startswith(('critic_', 'value.')):
            assert parameter.grad is not None, name
        else:
            assert parameter.grad is None, name
    tmp_root = Path(__file__).parent / 'runs' / 'tmp'
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix='test_model_') as temp:
        bundle = Path(temp, 'weights.npz')
        export_numpy(model, bundle)
        policy = NumpyPolicy.load(bundle)
        outputs = {k: v.numpy() for k, v in original.items()}
        npout = policy.forward(b)
        shadowout = policy.forward({k: v.numpy() for k, v in shadow.items()})
        for k in npout:
            np.testing.assert_array_equal(npout[k], shadowout[k])
        differences = []
        for k in outputs:
            differences.append(float(np.max(np.abs(outputs[k] - npout[k]))))
        hidden = critic_hidden = None
        for t in range(b['valid'].shape[1]):
            frame = {k: v[:, t] for k, v in b.items()}
            step = policy.step(frame, hidden, critic_hidden)
            critic_hidden = step['final_critic_hidden']
            hidden = step['hidden']
            for k in ('logits', 'values', 'termination_logits'):
                differences.append(float(np.max(np.abs(outputs[k][:, t] - step[k]))))
            valid = b['valid'][:, t]
            differences.append(float(np.max(np.abs(outputs['hidden'][valid, t] - hidden[valid]))))
        differences.append(float(np.max(np.abs(outputs['final_hidden'] - hidden))))
        differences.append(float(np.max(np.abs(outputs['final_critic_hidden'] - critic_hidden))))
        assert max(differences) < 1e-5, max(differences)
        # A bundle with swapped feature order must be rejected even if shapes match.
        with np.load(bundle, allow_pickle=False) as data:
            weights = {k: data[k] for k in data.files}
        metadata = json.loads(weights['metadata'].item())
        metadata['feature_schema']['allies'].reverse()
        weights['metadata'] = np.asarray(json.dumps(metadata))
        np.savez(bundle, **weights)
        try:
            NumpyPolicy.load(bundle)
        except ValueError as error:
            assert 'feature schema' in str(error)
        else:
            raise AssertionError("an incompatible schema was accepted")
    return dict(numpy_abs_max=max(differences), causal_prefix_abs_max=0., padding_dead_abs_max=0.,
                shadow_expert_change_abs_max=0., binding_changes_visible=True,
                legacy_torch_numpy_abs_max=_legacy_check(), legacy_v1_actions_unchanged=355,
                critic_actor_gradient_isolated=True, previous_targets_equivariant=True,
                edge_layers=2, attention_heads=4, independent_critic_memory=True)


def test_model():
    run()


if __name__ == '__main__':
    import json
    print(json.dumps(run(), sort_keys=True))
