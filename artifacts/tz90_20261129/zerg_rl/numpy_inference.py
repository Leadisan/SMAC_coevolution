"""NumPy-only export consumer; rejects accidentally supplied Protoss models."""
from rl_v3.numpy_inference import NumpyPolicy as BasePolicy


class NumpyPolicy(BasePolicy):
    @classmethod
    def load(cls, path):
        policy = super().load(path)
        if policy.metadata['config'].get('race') != 'zerg':
            raise ValueError('expected Zerg schema-3 weights')
        return policy
