"""Block summary of the three training arms. Usage: monitor2.py [block size] [arms ...]"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
size = int(sys.argv[1]) if len(sys.argv) > 1 else 50
arms = sys.argv[2:] or ['memless', 'hist', 'histshuf']
print('%-10s %-9s %6s %7s %8s %9s %-34s %7s %7s' % ('arm', 'updates', 'games', 'win', 'deviate', 'approx_kl', 'critic Brier (all / <=20 / >40) vs base', 'vloss', 'entropy'))
for arm in arms:
    path = HERE / 'runs' / arm / 'train_log.jsonl'
    if not path.exists():
        continue
    rows = [json.loads(l) for l in open(path) if l.strip()]
    for i in range(0, len(rows), size):
        b = rows[i:i + size]
        m = lambda key: sum(r[key] for r in b) / len(b)
        c = lambda k: sum(r['critic'][k] for r in b if k in r['critic']) / max(1, sum(1 for r in b if k in r['critic']))
        cb = lambda k: sum(r['critic_base'][k] for r in b if k in r['critic_base']) / max(1, sum(1 for r in b if k in r['critic_base']))
        print('%-10s %4d-%-4d %6d %7.3f %8.3f %9.5f %.3f/%.3f/%.3f vs %.3f/%.3f/%.3f %7.3f %7.4f' % (
            arm, b[0]['update'], b[-1]['update'], sum(r['episodes'] for r in b), m('win_rate'), m('deviation'), m('approx_kl'),
            c('all'), c('beats<=20'), c('beats>40'), cb('all'), cb('beats<=20'), cb('beats>40'), m('vloss'), m('entropy')))
