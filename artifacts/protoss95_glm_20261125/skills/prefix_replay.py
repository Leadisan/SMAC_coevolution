"""Prefix replay: G plays the whole game, except that before a given beat it copies the commands recorded for another
game of the same opening (a game played by the K0 module). From that beat on G decides alone. The result is what G
would have done from that state: the same-prefix control for one trigger of the skill.

variant = "<script name>~<source arm>"
trials/scripts/<script name>.json maps "<split>/<scene>" to the first beat at which G decides. The copied commands
are read from the source arm's trace of the same opening. G is called on every beat, also while its orders are
replaced, so its internal state follows the real history.
"""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import support14  # noqa: E402  the frozen deployment G

G_VARIANT = 'hold=on|p_f_len=64|enroute=always|hold_muster=on|contact=1|combat=kite'
TRIALS = ROOT / 'artifacts/protoss95_glm_20261125/trials'


class TeamPolicy:
    telemetry = {}

    def __init__(self, variant):
        script, source = variant.split('~')
        self.inner = support14.TeamPolicy(G_VARIANT)
        self.table = json.loads((TRIALS / 'scripts' / (script + '.json')).read_text())
        self.source, self.script = source, script
        self.key, self.prefix, self.step = None, [], 0

    def bind(self, split, scene):
        self.key = '%s/%03d' % (split, scene)
        start = self.table.get(self.key, self.table.get('%s/%d' % (split, scene)))
        if not start:
            return
        home = TRIALS / 'games' / split / self.source / ('%03d' % scene)
        attempt = json.loads((home / 'complete.json').read_text())['attempt']
        with gzip.open(home / str(attempt) / 'trace.jsonl.gz', 'rt') as f:
            self.prefix = [json.loads(line)['actions'] for line in f][:start]
        assert len(self.prefix) == start, (self.key, start, len(self.prefix))

    def act(self, payload, base_actions):
        orders = [int(x) for x in self.inner.act(payload, base_actions)]
        if self.step < len(self.prefix):
            orders = [int(x) for x in self.prefix[self.step]]
        self.step += 1
        self.telemetry = dict(self.inner.telemetry, prefix=dict(key=self.key, until=len(self.prefix)))
        return orders
