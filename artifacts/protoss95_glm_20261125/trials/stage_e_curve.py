"""Stage E curve: one row per generation from the orchestrator's curve file, and the best tracked snapshot.

  stage_e_curve.py [curve.jsonl]
"""
import json
import sys
from pathlib import Path


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else 'rlv3_ppo_curve_s3.jsonl')
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    print('| 代 | 采样胜率 | value_loss | entropy | approx_kl | reference_kl | clip_fraction | 开发跟踪 总体 | 200 自然 | 100 难子群 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in rows:
        t, d = r['train'], r['dev']
        tracked = ('%d/300' % d['overall']['wins'], '%d/%d' % (d['natural']['wins'], d['natural']['games']), '%d/%d' % (d['hard']['wins'], d['hard']['games'])) if d else ('—', '—', '—')
        print('| %d | %.1f%%（%d/%d） | %.4f | %.4f | %.4f | %.4f | %.4f | %s | %s | %s |' % (
            r['generation'], 100 * r['sampling']['win_rate'], r['sampling']['wins'], r['episodes'], t['value_loss'], t['entropy'],
            t['approx_kl'], t['reference_kl'], t['clip_fraction'], *tracked))
    tracked = [r for r in rows if r['dev']]
    if tracked:
        best = max(tracked, key=lambda r: (r['dev']['overall']['wins'], -r['generation']))
        print('BEST_PPO: generation %d, tracking wins %d/300 (natural %d/%d, hard %d/%d), checkpoint %s' % (
            best['generation'], best['dev']['overall']['wins'], best['dev']['natural']['wins'], best['dev']['natural']['games'],
            best['dev']['hard']['wins'], best['dev']['hard']['games'], best['checkpoint']))


if __name__ == '__main__':
    main()
