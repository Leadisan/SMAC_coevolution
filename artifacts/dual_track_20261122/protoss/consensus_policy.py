"""Second local round: switch only the acceptance tree of the frozen library controller."""
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('dual_round1_policy',HERE/'policy.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
class TeamPolicy(old.TeamPolicy):
    def __init__(self,variant):
        assert variant=='consensus_tree'
        super().__init__('dispatch')
        self.tree=json.loads((HERE/'consensus_checkpoint.json').read_text())['tree']
