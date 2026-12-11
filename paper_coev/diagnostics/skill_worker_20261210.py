"""Private worker: support resets after an option ends before battle termination.

Keep the official simulator and frozen production worker files unchanged.
"""
from paper_coev import sc2_worker_proc as worker
from smacv2.env.starcraft2.starcraft2 import StarCraft2Env

_original_reset = StarCraft2Env.reset


def option_reset(self, episode_config=None):
    # Native SMAC uses completed BATTLES as its test for whether SC2 was launched.
    # An option may end before any battle completes. Preserve the live process and
    # let the worker-selected restart (warm or seeded create/join) handle reset.
    if getattr(self, '_controller', None) is not None:
        self._episode_count = max(1, self._episode_count)
    return _original_reset(self, episode_config or {})


StarCraft2Env.reset = option_reset

if __name__ == '__main__':
    worker.main()
