"""Block summary of the training log."""
import json
import sys
from pathlib import Path

rows = [json.loads(l) for l in open(Path(__file__).resolve().parent / 'train_log.jsonl') if l.strip()]
size = int(sys.argv[1]) if len(sys.argv) > 1 else 25
print('%-10s %5s %7s %9s %8s %9s %7s' % ('updates', 'games', 'win', 'deviate', 'entropy', 'approx_kl', 'vloss'))
for i in range(0, len(rows), size):
    block = rows[i:i + size]
    mean = lambda key: sum(r[key] for r in block) / len(block)
    print('%4d-%-5d %5d %7.3f %9.3f %8.4f %9.5f %7.3f' % (block[0]['update'], block[-1]['update'], sum(r['episodes'] for r in block), mean('win_rate'), mean('deviation'), mean('entropy'), mean('approx_kl'), mean('vloss')))
