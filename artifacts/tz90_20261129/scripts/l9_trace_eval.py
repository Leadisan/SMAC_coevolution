"""Work order #L-9, phase A: per-beat public traces of BEST_Z_EXPERT on z_dev + z_dev2, with the expert's own branch flags.

  l9_trace_eval.py --split z_dev  [--workers 20] [--start 0] [--count 300] [--out DIR] [--arm ARM]
                    (resumable: an episode whose result.json already carries trace_full_sha is not played again)

The 600 games are the historical BEST_Z_EXPERT evaluation (z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0:
z_dev 204/300, z_dev2 197/300). run_eval.py already has --trace, but its slim rows carry no public relations and no
expert-internal flags, so this wrapper reuses run_eval.py's warm engine and worker machinery read-only and adds:

  per beat   the public state the expert saw: every living ally (type, position, HP, max HP, weapon cooldown), every
             visible enemy (type, position, HP), each ally's relation to each visible enemy (distance, attack available,
             in weapon range), the game loop;
  decisions  the tactical base's commands and its mode, the forward model's gain and the units whose command it changed,
             the executed commands;
  branches   which inline branch of CleanZergBase.act decided each unit's command that beat, obtained with sys.settrace
             on that one function's line events (the source is not modified): muster_flee, muster_shot, muster_stop,
             slot_move, slot_hold, evade_enter (a Baneling within the evade radius and not shootable right now),
             kill_shot, evade_move, kite_enter, kite_move, focus_fire, annulus_stop, bane_attack, bane_approach, approach.

After the games, every outcome is compared game by game with the historical records under runs/<split>/z_v1_clean_fm48
(the consistency hard check); a mismatch makes the step fail. run_eval.py, the policies and the sources are not modified.
"""
import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
sys.path.insert(0, str(TZ))
import run_eval                                   # noqa: E402  (sets its own temp root inside RSI-STAR, no SC2 on import)

HISTORICAL = 'z_v1_clean_fm48'
ARM = 'z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0'
LING, HYDRA, BANE = 105, 107, 9


# ---------------------------------------------------------------------------------------------- the per-process sink
class Sink:
    def __init__(self):
        self.rows, self.current = [], None

    def begin(self, state):
        allies = {k: u for k, u in state['allies'].items() if u['alive']}
        foes = state['visible_enemies']
        self.current = dict(
            t=len(self.rows), loop=state['game_loop'],
            ally={k: [int(u['unit_type_id']), [round(float(u['position'][0]), 3), round(float(u['position'][1]), 3)],
                      round(float(u['health']), 2), round(float(u['max_health']), 2), round(float(u['weapon_cooldown_loops']), 2)]
                  for k, u in allies.items()},
            enemy={e: [int(v['unit_type_id']), [round(float(v['position'][0]), 3), round(float(v['position'][1]), 3)],
                        round(float(v['health']), 2), round(float(v['max_health']), 2)] for e, v in foes.items()},
            rel={k: {e: [round(float(r['distance']), 3), bool(r['smac_attack_available']), bool(r['in_weapon_range'])]
                     for e, r in state['relations'][k].items() if e in foes} for k in allies},
            base=None, mode=None, acts=None, fm=None, br={})

    def base_done(self, out):
        acts, mode = out
        self.current['base'], self.current['mode'] = [int(x) for x in acts], str(mode)

    def fm(self, before, after, gain):
        after = [int(x) for x in after]
        self.current['fm'] = dict(gain=round(float(gain), 4), changed=[i for i in range(5) if int(before[i]) != after[i]], acts=after)

    def end(self, out):
        acts, mode = (out if isinstance(out, tuple) else (out, ''))
        self.current['acts'] = [int(x) for x in acts]
        self.current['fmode'] = str(mode)
        self.rows.append(self.current)
        self.current = None

    def branch(self, unit, tag):
        if self.current is not None and unit is not None:
            self.current['br'].setdefault(str(int(unit[1:])), []).append(tag)


SINK = Sink()
_TAGS, _ACT_CODE = {}, None


def _local(frame, event, arg):
    if event == 'line':
        tag = _TAGS.get(frame.f_lineno)
        if tag:
            SINK.branch(frame.f_locals.get('k'), tag)
    return _local


def _tracer(frame, event, arg):
    return _local if frame.f_code is _ACT_CODE else None


def build_tags(base_cls):
    """Line number -> branch tag, read from the function's own source so a moved line cannot silently mislabel."""
    import inspect
    lines, start = inspect.getsourcelines(base_cls.act)

    def find(text, occurrence=1):
        hits = [start + i for i, line in enumerate(lines) if text in line]
        if len(hits) < occurrence:
            raise ValueError('branch marker not found in %s.act: %r' % (base_cls.__name__, text))
        return hits[occurrence - 1]

    tags = {
        find('out[i] = _towards(s, k, self.anchor)'): 'muster_flee',
        find('out[i] = 6 + int(tgt[1:])', 1): 'muster_shot',
        find('out[i] = 1', 1): 'muster_stop',
        find('out[i] = 1', 2): 'slot_hold',
        find('out[i] = _towards(s, k, slot)'): 'slot_move',
        find('out[i] = 6 + int(tgt[1:])', 2): 'bane_attack',
        find('out[i] = _towards(s, k, foes[tgt]["position"])', 1): 'bane_approach',
        find('killable_bane = ['): 'evade_enter',
        find('tgt = killable_bane[0]'): 'kill_shot',
        find('out[i] = max(opts)[1]', 1): 'evade_move',
        find('close_lings = ['): 'kite_enter',
        find('out[i] = max(opts)[1]', 2): 'kite_move',
        find('tgt = min(legal, key=pick_legal)'): 'focus_fire',
        find('out[i] = 1', 3): 'annulus_stop',
        find('out[i] = _towards(s, k, foes[tgt]["position"])', 2): 'approach',
    }
    if len(set(tags.values())) != len(tags):
        raise ValueError('two source lines map to one branch tag')
    return tags


class TracingPolicy:
    """Wraps the expert; every call is forwarded unchanged and only observed."""

    def __init__(self, inner):
        global _TAGS, _ACT_CODE
        self._inner = inner
        self._base_act = inner.base_pol.act
        self._fm = inner._apply_fm
        _TAGS = build_tags(type(inner.base_pol))
        _ACT_CODE = self._base_act.__func__.__code__
        inner.base_pol.act = self._traced_base
        inner._apply_fm = self._traced_fm
        SINK.rows.clear()

    def _traced_base(self, state, tracker):
        acts, mode = self._base_act(state, tracker)
        SINK.base_done((acts, mode))
        return acts, mode

    def _traced_fm(self, state, acts):
        out = self._fm(state, acts)
        SINK.fm(acts, out[0], out[1])
        return out

    def act(self, state, base_acts):
        SINK.begin(state)
        sys.settrace(_tracer)
        try:
            out = self._inner.act(state, base_acts)
        finally:
            sys.settrace(None)
        SINK.end(out)
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


ORIGINAL_RUN_EPISODE = run_eval._run_episode


def traced_episode(race, split, arm, ep_idx, manifest_path, out_dir, save_trace, save_replay):
    """run_eval._run_episode, plus the full trace of the policy's beats written next to its result."""
    from policies import make_policy
    ep_dir = Path(out_dir) / f'{ep_idx:04d}'
    res_path = ep_dir / 'result.json'
    if res_path.exists():
        record = json.loads(res_path.read_text(encoding='utf-8'))
        if record.get('trace_full_sha'):
            return record
        res_path.unlink()                               # a result of this wrapper written before its trace: replay it
    seen = {}

    def traced_make_policy(race_, arm_):
        inner = make_policy(race_, arm_)
        seen['policy'] = TracingPolicy(inner)
        return seen['policy']

    import policies as registry                         # _run_episode resolves make_policy through this module each call
    registry.make_policy = traced_make_policy
    try:
        result = ORIGINAL_RUN_EPISODE(race, split, arm, ep_idx, manifest_path, out_dir, False, False)
    finally:
        registry.make_policy = make_policy
    rows = SINK.rows
    counts = {}
    for row in rows:
        for tags in row['br'].values():
            for tag in tags:
                counts[tag] = counts.get(tag, 0) + 1
    trace_path = ep_dir / 'trace_full.json.gz'
    with gzip.open(trace_path, 'wt', compresslevel=3) as handle:
        json.dump(rows, handle, separators=(',', ':'))
    result.update(trace_full_sha=hashlib.sha256(trace_path.read_bytes()).hexdigest(), beats=len(rows),
                  branch_counts=counts, fm_changed_beats=sum(1 for r in rows if r['fm'] and r['fm']['changed']),
                  trace_format='l9-full-v1')
    temporary = res_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    temporary.replace(res_path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', required=True, choices=('z_dev', 'z_dev2'))
    parser.add_argument('--arm', default=ARM)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=300)
    parser.add_argument('--workers', type=int, default=20)
    parser.add_argument('--out', default=None)
    parser.add_argument('--historical', default=HISTORICAL, help='tag of the records to align with, under runs/<split>/')
    parser.add_argument('--no-align', action='store_true', help='smoke runs on a scratch directory only')
    a = parser.parse_args()
    run_eval._run_episode = traced_episode
    manifest_path = TZ / 'manifests' / f'{a.split}.json'
    out_dir = Path(a.out) if a.out else TZ / 'runs/l9_audit/z_expert_traces' / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    indices = list(range(a.start, a.start + a.count))
    todo = [i for i in indices if not ((out_dir / f'{i:04d}' / 'result.json').is_file()
                                       and json.loads((out_dir / f'{i:04d}' / 'result.json').read_text()).get('trace_full_sha'))]
    started = time.time()
    print(f'[{a.split}] total={len(indices)} todo={len(todo)} workers={a.workers} out={out_dir}', flush=True)
    if todo:
        n = max(1, min(a.workers, len(todo)))
        chunks = [todo[k::n] for k in range(n)]
        args = [(('zerg'), a.split, a.arm, ch, str(manifest_path), str(out_dir), True, False, False) for ch in chunks if ch]
        done = 0
        with cf.ProcessPoolExecutor(max_workers=len(args)) as pool:
            futures = [pool.submit(run_eval._worker_chunk, ca) for ca in args]
            for future in cf.as_completed(futures):
                done += len(future.result())
                print(f'  chunk done ({done}/{len(todo)}, elapsed={time.time() - started:.1f}s)', flush=True)
    results = [json.loads((out_dir / f'{i:04d}' / 'result.json').read_text(encoding='utf-8')) for i in indices]
    wins = sum(r['outcome'] == 'win' for r in results)
    report = dict(split=a.split, arm=a.arm, games=len(results), wins=wins, seconds=round(time.time() - started, 1),
                  beats=sum(r.get('beats', 0) for r in results), workers=a.workers)
    if not a.no_align:
        history_dir = TZ / 'runs' / a.split / a.historical
        problems = []
        hist_wins = 0
        for r in results:
            h = json.loads((history_dir / f"{r['index']:04d}" / 'result.json').read_text())
            hist_wins += h['outcome'] == 'win'
            if h['outcome'] != r['outcome'] or h['seed'] != r['seed']:
                problems.append(f"game {r['index']}: outcome {r['outcome']} vs historical {h['outcome']} (seed {r['seed']} / {h['seed']})")
            elif any(h.get(k) != r.get(k) for k in ('ally_hp_left', 'enemy_hp_left', 'steps')):
                problems.append(f"game {r['index']}: same outcome but a different end state {[(k, r.get(k), h.get(k)) for k in ('ally_hp_left', 'enemy_hp_left', 'steps') if h.get(k) != r.get(k)]}")
        report.update(historical=a.historical, historical_wins=hist_wins, aligned=not problems, problems=problems[:20])
        print(f"alignment with {a.historical}: new {wins}/{len(results)}, historical {hist_wins}/{len(results)}, "
              f"{'every game identical' if not problems else '%d PROBLEM(S)' % len(problems)}", flush=True)
        for line in problems[:20]:
            print('  PROBLEM ' + line, flush=True)
    (out_dir / 'trace_summary.json').write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report.get('aligned', True) else 1


if __name__ == '__main__':
    sys.exit(main())
