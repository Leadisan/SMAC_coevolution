"""Deploy the archived Protoss v6 reference with its published preset."""
import hashlib
import json
from pathlib import Path

from bridge import runner, skill_runtime

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'SMAC_skills/skills/baseline_v6_20261024'
FLAGS = ['--method','adaptive-skill','--skill-version','baseline_v6_20261024',
         '--adaptive-posture','balanced','--skill-max-steps','4',
         '--adaptive-window-fire','--adaptive-range-preserving-move','--adaptive-target-scoring',
         '--adaptive-coordinated-approach','--adaptive-safe-reentry','--adaptive-accurate-damage',
         '--adaptive-critical-escape','--adaptive-planned-reentry','--adaptive-engagement-commitment',
         '--unit-value-mode','contextual','--unit-value-spatial-context']


class TeamPolicy:
    def __init__(self, variant):
        assert variant == 'legacy_v6'
        options = runner.parser().parse_args(['run', *FLAGS, '--manifest', 'unused', '--output-dir', 'unused'])
        kwargs = skill_runtime.manager_configuration(options)['manager_kwargs']
        self.manager = skill_runtime.load_manager('baseline_v6_20261024')(**kwargs)
        self.manager.reset()
        self.telemetry = None

    def act(self, payload, base_actions):
        if not self.manager.active:
            self.manager.select('adaptive_focus_fire', posture='balanced')
        actions, metrics = self.manager.step(payload, len(base_actions))
        self.telemetry = {'skill': 'v6_adaptive_focus_fire', 'status': metrics.get('status')}
        return actions
