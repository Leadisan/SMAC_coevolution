"""Public geometry and the actual tensor-sharing path used by four BC workers."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from .paths import configure_runtime, TEMP_ROOT
configure_runtime()
import numpy as np
import torch
from .features import FeatureBuilder, geometry_features
from .test_features import trace_row, BASE, EXECUTED


class WorkerDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, index):
        return torch.tensor([index, index+1]), tempfile.gettempdir()


class GeometryTests(unittest.TestCase):
    def test_geometric_values_band_cooldown_and_enemy_motion(self):
        builder = FeatureBuilder()
        row = trace_row(1)
        row['allies']['u0'][1] = [8., 8.]
        row['allies']['u0'][4] = 5.
        row['visible_enemies']['e3'] = [74, [15., 8.], 80., 80., None]
        row['masks'][0][9] = 0
        current = builder.build(row, [1,1,0,0,0])
        g = current['self_geometry'][0]
        np.testing.assert_array_equal(g[:4], [.75,.25,.75,.25])
        np.testing.assert_array_equal(g[8:11], [0.,1.,5/32])
        e = current['enemy_edges'][0,3]
        np.testing.assert_allclose(e, [7/16,0.,7/16,-.25/8,-.25/8,0.,1.,0.], atol=1e-7)
        self.assertEqual(current['ally_edges'][0,0,3], -1.25/4)
        self.assertEqual(current['ally_edges'][0,0,4], 1.)
        builder.commit([1,1,0,0,0])
        row['step'] = 2
        row['visible_enemies']['e3'][1][0] -= .5
        next_frame = builder.build(row, [1,1,0,0,0])
        self.assertAlmostEqual(float(next_frame['enemy_edges'][0,3,-1]), 1.)
        # History displacement, not an unobserved enemy command or true cooldown.
        self.assertEqual(current['enemy_edges'][0,3,-1], 0.)

    def test_dead_hidden_zero_and_current_teacher_not_a_feature(self):
        one = FeatureBuilder().build(trace_row(1), BASE)
        other = FeatureBuilder().build(trace_row(1), EXECUTED)
        for key in ('self_geometry','ally_edges','enemy_edges'):
            np.testing.assert_array_equal(one[key], other[key])
        self.assertFalse(one['self_geometry'][2:].any())
        self.assertFalse(one['ally_edges'][2:].any())
        self.assertFalse(one['ally_edges'][:,2:].any())
        self.assertFalse(one['enemy_edges'][:,[0,1,2,4]].any())
        poisoned = deepcopy(one)
        poisoned['allies'][~one['alive']] = np.nan
        poisoned['enemies'][~one['enemy_mask']] = np.nan
        for key, value in geometry_features(poisoned).items():
            np.testing.assert_array_equal(value, one[key])

    def test_two_axis_permutation_and_batched_reconstruction(self):
        row = trace_row(1)
        row['allies']['u2'] = [4,[4.,5.],190.,140.,12.]
        row['masks'][2] = row['masks'][0].copy()
        row['visible_enemies']['e1'] = [74,[5.,6.],70.,50.,None]
        row['masks'][2][7] = 1
        original = FeatureBuilder().build(row, [9,1,7,0,0])
        a, e = np.array([2,4,1,0,3]), np.array([3,0,4,2,1])
        inverse_e = np.argsort(e)
        swapped = deepcopy(row)
        swapped['allies'] = {f'u{i}':deepcopy(row['allies'][f'u{j}']) for i,j in enumerate(a) if f'u{j}' in row['allies']}
        swapped['visible_enemies'] = {f'e{i}':deepcopy(row['visible_enemies'][f'e{j}']) for i,j in enumerate(e) if f'e{j}' in row['visible_enemies']}
        masks = np.asarray(row['masks'])[a]
        swapped['masks'] = np.concatenate((masks[:,:6],masks[:,6:][:,e]),axis=-1).tolist()
        actions = np.array([9,1,7,0,0])[a]
        attack = actions >= 6
        actions[attack] = 6 + inverse_e[actions[attack]-6]
        actual = FeatureBuilder().build(swapped,actions)
        np.testing.assert_array_equal(actual['self_geometry'], original['self_geometry'][a])
        np.testing.assert_array_equal(actual['ally_edges'],original['ally_edges'][a][:,a])
        np.testing.assert_array_equal(actual['enemy_edges'],original['enemy_edges'][a][:,e])
        batched = {key:np.stack([value,value]) for key,value in original.items()}
        for key,value in geometry_features(batched).items():
            np.testing.assert_array_equal(value,batched[key])

    def test_four_workers_share_tensors_using_short_data_disk_tmpdir(self):
        configure_runtime()
        self.assertEqual(Path(tempfile.gettempdir()), TEMP_ROOT)
        self.assertLess(len(str(TEMP_ROOT).encode()), 45)
        loader = torch.utils.data.DataLoader(WorkerDataset(), batch_size=2, num_workers=4,
                                            multiprocessing_context='spawn')
        values = []
        for batch, folders in loader:
            values.extend(batch[:,0].tolist())
            self.assertTrue(all(Path(folder) == TEMP_ROOT for folder in folders))
        self.assertEqual(values, list(range(16)))


if __name__ == '__main__':
    unittest.main()
