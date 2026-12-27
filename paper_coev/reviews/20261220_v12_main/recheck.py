"""Post-exit V12 reconstruction, independent of training, evaluation and score modules.

Run with Python + NumPy after *both* exit markers have reached 0.  --self-test
uses only synthetic inputs.  The sole output, rechecked.json, is published
atomically after the receipts, crossed comparisons and decisions all agree.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import struct
import zlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RUN = ROOT / 'paper_coev/runs/bicoskill_v12_1m_s5100'
ARCH = RUN.parent / 'bicoskill_v10_1m_s3100'
SEEDS = tuple(map(str, range(5100, 5900, 100)))
ARMS = 'ABCD'
SKILLS = '123'
MAIN, OTHER = 'blind_512', 'matched_256'
COMMON = (*ARMS, 'base', 'r1')
GROUPS = {MAIN: (*COMMON, 'r2', 'add_only', 'old_only', 'drop1', 'drop2'), OTHER: COMMON}
EXP = 'explore_192'
SPLITS = ('smoke_48', EXP, 'confirm1_128', 'confirm2_128', 'confirm3_128', MAIN, OTHER)
BUDGET = (183336, 183336, 183328)
PRIMARY = ('D-A', 'D-B', 'D-C', 'D-r1')
HEADER = 'panel seed arm case sc2_seed hash won length actions cell roster 1 2 3 parallel_steps job spawn'.split()
HASHES = ('paired.csv', 'results.json', 'test_lock.json', 'tests_complete.json', 'dev_audit.json',
          'V12_REPORT.md', 'METHOD.md', 'base.sha256', 'queue.sha256', 'study.sha256', 'splits.json')
COLUMNS = 'demo skill_train pre_option combat dev_eval test_eval'.split()


def check(ok, where):
    if not ok:
        raise ValueError(str(where))


def equal(actual, expected, where):
    """Report the first differing location, including in deeply nested records."""
    if actual == expected:
        return
    if isinstance(actual, dict) and isinstance(expected, dict):
        check(actual.keys() == expected.keys(),
              f'{where}: missing {sorted(expected.keys()-actual.keys())[:6]}, extra {sorted(actual.keys()-expected.keys())[:6]}')
        for k in expected:
            equal(actual[k], expected[k], f'{where}/{k}')
    if isinstance(actual, (tuple, list)) and type(actual) is type(expected):
        check(len(actual) == len(expected), f'{where}: length {len(actual)}, expected {len(expected)}')
        for i, (a, b) in enumerate(zip(actual, expected)):
            equal(a, b, f'{where}[{i}]')
    raise ValueError(f'{where}: found {str(actual)[:160]!r}, expected {str(expected)[:160]!r}')


def guard():
    for name in ('launch.exit', 'main.exit'):
        marker = RUN / name
        check(marker.is_file() and marker.read_text().strip() == '0',
              f'{name} absent or not 0. Refusing to open any run data.')


def load(path):
    with path.open(encoding='utf8') as f:
        return json.load(f)


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check_manifests():
    for name in ('queue.sha256', 'base.sha256', 'study.sha256'):
        lines = (RUN / name).read_text().splitlines()
        check(lines, f'empty {name}')
        for line in lines:
            checksum, file = line.split(maxsplit=1)
            equal(sha(ROOT / file.lstrip('*')), checksum, name + '/' + file)


def read_panels():
    saved = load(RUN / 'splits.json')['panels']
    equal(sorted(saved), sorted(SPLITS), 'splits')
    ids, seeds, resets = set(), set(), set()
    panels = {}
    balance = Counter()
    for name in SPLITS:
        p = load(RUN / 'panels' / (name + '.json'))
        n = int(name.split('_')[-1])
        equal((p['n_units'], p['race'], p['n_episodes'], len(p['cases'])), (5, 'protoss', n, n), name)
        equal(p['sha256'], saved[name], name + '/lock')
        equal(digest(p['cases']), saved[name], name + '/digest')
        for i, c in enumerate(p['cases']):
            rc = c['reset_config']
            teams = rc['team_gen']
            ally = teams['ally_team']
            fp = digest([ally, teams['enemy_team'], rc['ally_start_positions']['item'],
                         rc['enemy_start_positions']['item']])
            check(i == c['ep_idx'] and c['case_id'] not in ids and c['seed'] not in seeds
                  and fp not in resets, f'{name}/{i}: duplicate or out-of-order case')
            equal(c['case_id'], digest({k: v for k, v in c.items() if k not in ('case_id', 'ep_idx')}),
                  f'{name}/{i}/case identity')
            ids.add(c['case_id'])
            seeds.add(c['seed'])
            resets.add(fp)
            if name == OTHER:
                check(Counter(ally) == Counter(teams['enemy_team']),
                      f'{name}/{i}: asymmetric roster')
                balance[ally.count('stalker'), ally.count('zealot'), c['geometry']] += 1
        panels[name] = p
    equal(dict(balance), {(s, 5-s, g): 64 for s in (2, 3) for g in ('reflect', 'surrounded')},
          'matched roster balance')
    return panels, resets


def native(record, field, column, workers, expected):
    counts = record[field]
    check(set(counts) <= set(COLUMNS) and counts[column] == expected and sum(counts.values()) == expected,
          f"{record['journal']}: ledger {counts}, expected {expected} {column}")
    paths = list(Path(record['journal']).glob('worker_*.steps'))
    equal(len(paths), workers, 'worker count ' + record['journal'])
    token = (column + ' ok\n').encode('ascii')
    total = 0
    for file in paths:
        b = file.read_bytes()
        n = b.count(token)
        check(n * len(token) == len(b), f'partial or misclassified step in {file}')
        if workers == 8 and field == 'steps':
            equal(n * workers, expected, 'unbalanced training ' + str(file))
        total += n
    equal(total, expected, 'native ledger ' + record['journal'])


def physical():
    usage, partial = Counter(), []
    tokens = {k: (k + ' ok\n').encode('ascii') for k in COLUMNS}
    for file in sorted(RUN.rglob('*.steps')):
        b = file.read_bytes()
        parts = {k: b.count(t) for k, t in tokens.items() if t in b}
        if sum(len(tokens[k])*n for k, n in parts.items()) != len(b):
            partial.append(str(file))
        else:
            usage.update(parts)
    return dict(usage), partial


def base_model(s, excluded):
    d = ARCH / 'seeds' / f's{int(s)-2000}'
    equal((d/'stage1.exit').read_text().strip(), '0', 'V10 stage1/' + s)
    previous = None
    for label, col, n in [('bc_init/bc_receipt', 'demo', 20000), ('s1a_atomic/receipt', 'skill_train', 180000),
                          ('s1b_coop/receipt', 'skill_train', 250000)]:
        r = load(d / 'stage1_kbase' / (label+'.json'))
        native(r, 'ledger', col, 8, n)
        check(excluded.isdisjoint(itertools.chain.from_iterable(r['resets'])), f'base overlaps evaluation {s}/{label}')
        if previous is None:
            equal(r['demo_steps'], n, label)
            model, previous = r['v9_bc_ckpt'], r['v9_bc_sha']
        else:
            equal((r['init_sha'], r['total_native_steps']), (previous, n), label)
            model, previous = r['ckpt'], r['final_sha']
        equal(sha(model), previous, 'base checkpoint ' + model)
    return dict(ckpt=model, sha=previous)


def read_calls():
    model = 'gpt-6.3-astra'
    records, answers, sessions = {}, {}, set()
    for folder in sorted((RUN/'calls').iterdir()):
        k = folder.name
        a = load(folder / 'accepted.json')
        path = folder / a['attempt']
        req, res = load(path / 'request.json'), load(path / 'result.json')
        argv = req['argv']
        check(req['model_requested'] == res['model_requested'] == a['model_requested'] == argv[argv.index('--model')+1] == model
              and 'model_reasoning_effort="high"' in argv and res['effort'] == a['effort'] == 'high'
              and res['status'] == 'complete' and res['returncode'] == 0 and res['provider'] == 'codex'
              and res['model_reported'] == a['model_reported'] and res['model_reported'] in (None, model),
              k + ': model or effort')
        session = res['conversation_id']
        check(session and session not in sessions, k + ': missing or reused session')
        sessions.add(session)
        check(sha(path/'prompt.txt') == res['prompt_sha256'] == req['prompt_sha256']
              and sha(path/'events.jsonl') == res['events_sha256']
              and digest(load(path/'schema.json')) == res['schema_sha256']
              and digest(a['answer']) == res['response_sha256']
              and a['answer'] == load(path/'response.json') and a['usage'] == res['usage'], k + ': response provenance')
        records[k] = dict(sha=sha(folder/'accepted.json'), prompt=res['prompt_sha256'], usage=a['usage'],
                          attempts=len(list(folder.glob('attempt_*'))), reported=res['model_reported'])
        answers[k] = a['answer']
    equal(len(records), 312, 'distinct accepted calls')
    return records, answers


# Training records have compact JSON frames, then a second compressed observation
# stream. Hash the entire block and extract only roles for counting actual exposure.
ROLE_KEY = re.compile(rb'"roles":(\[[^\]]*\])')


@lru_cache(maxsize=1200)
def role_counts(data):
    names = json.loads(data)
    check(len(names) == 5 and set(names) <= {'base', *SKILLS}, f'bad role list {names}')
    return {k: names.count(k) for k in SKILLS if k in names}


def exposure_archive(r, j, n):
    tag, key = j['tag'], j['learner']
    arc, stats = r['archive'], r['stats']
    equal(arc['workers'], 8, tag + '/workers')
    steps, resets, cut = [0]*8, [0]*8, set()
    seen_counts = Counter()
    blob = hashlib.sha256()
    with Path(arc['path']).open('rb') as f:
        for i, e in enumerate(arc['episodes']):
            w, size = e['env'], e['size']
            where = f'{tag}/archive/{i}'
            check(0 <= w < 8 and w not in cut and 0 < e['json_bytes'] < size and e['steps'] > 0, where)
            equal((e['i'], e['offset'], e['reset'], e['start']), (i, f.tell(), resets[w], w + 8*steps[w]), where)
            resets[w] += 1
            steps[w] += e['steps']
            if e['win'] is None:
                cut.add(w)
            else:
                seen_counts.update(episodes=1, wins=int(e['win']))
            block = f.read(size)
            blob.update(block)
            check(len(block) == size and hashlib.sha256(block).hexdigest() == e['sha'], where + ' block hash')
            roles = ROLE_KEY.findall(zlib.decompress(block[:e['json_bytes']]))
            check(len(roles) == e['steps']+1 and roles.pop() == b'[]', where + ' frame count')
            entries, parallel = {}, 0
            for t, data in enumerate(roles):
                active = role_counts(data)
                parallel += len(active) > 1
                if key in active:
                    seen_counts['agents'] += active[key]
                    seen_counts['frames'] += 1
                    seen_counts['parallel'] += len(active) > 1
                    for old in entries:
                        if old != key:
                            seen_counts['after_'+old] += 1
                for old, count in active.items():
                    entries.setdefault(old, t)
                    if old != key:
                        seen_counts['retained_'+old] += count
                        seen_counts['parallel_'+old] += key in active
            seen_counts['active_episodes'] += key in entries
            check(entries.keys() <= j['lib'].keys(), where + ' unassigned teammate')
            equal((entries, parallel), (e['entries'], e['parallel_steps']), where + '/actual activation')
        check(not f.read(1) and blob.hexdigest() == arc['sha'], tag + ' trailing bytes or archive hash')
    equal(steps, [n//8]*8, tag + '/lane steps')
    seen_counts.update(steps=n, active=seen_counts['agents'], archived_steps=n, archived_truncated=len(cut),
                       archived_episodes=len(arc['episodes']), resets=seen_counts['episodes']+8)
    for k in ('agents', 'frames', 'parallel', 'episodes', 'wins', 'active_episodes',
              *(f'{label}_{skill}' for label in ('retained', 'parallel', 'after') for skill in SKILLS)):
        seen_counts[k] += 0
    for k, v in seen_counts.items():
        equal(stats.get(k, 0), v, f'{tag}/archive/{k}')
    equal([len(x) for x in r['resets']], [resets[w]+int(w not in cut) for w in range(8)], tag + '/resets')


def verify_training(r, j, excluded, first):
    tag, rnd, s = j['tag'], j['round'], j['seed']
    n, st = BUDGET[rnd-1], r['stats']
    native(r, 'steps', 'skill_train', 8, n)
    equal(r['native_seed'], 10000*s + 30100000 + 80000*rnd, tag + '/native seed')
    check(r['old_unchanged'] is True and excluded.isdisjoint(itertools.chain.from_iterable(r['resets'])),
          tag + ': altered frozen policies or reused panel')
    check(len(r['first']) == 8 and all(r['first']) and r['initial_net'], tag + ': missing initial state')
    sig = [r['initial_net'], r['first'], [x[0] for x in r['resets']]]
    equal(sig, first.setdefault((s, rnd), sig), tag + '/paired initialization')
    inactive = st['updates'] == 0 or r['skip_norm'] == r['net_norm'] == 0
    check(r['inactive'] == inactive == bool(st['inactive']) and (inactive or st['active'] > 0), tag + '/updates')
    equal(sorted(r['snapshots']), ['early', 'late'], tag + '/snapshot labels')
    for k, snap in r['snapshots'].items():
        checkpoint = RUN/'jobs'/tag/(k+'.pt')
        equal(snap, dict(ckpt=str(checkpoint), sha=sha(checkpoint), steps=n if k == 'late' else math.ceil(n/2048)*1024),
              tag + '/' + k)
    exposure_archive(r, j, n)
    return dict(snapshot=r['snapshots']['late'], stats=st)


def verify_trace(t, length, where, keep):
    frames = t['trace']
    check(t['total_episode_steps'] == t['final']['step'] == length == len(frames)-1
          and not frames[-1]['commands'], where + ' terminal frame')
    action, active, entries = hashlib.sha256(), Counter(), {}
    parallel = alive = 0
    prefix = []
    for i, f in enumerate(frames[:-1]):
        roles, commands = f['roles'], f['commands']
        check(f['step'] == i and len(roles) == len(commands) == len(f['avail']) == 5
              and all(0 <= a < 11 and mask & (1 << a) for a, mask in zip(commands, f['avail']))
              and f['prefix'] == action.hexdigest()[:16], f'{where}/frame {i}')
        action.update(struct.pack('<5q', *commands))
        skills = set(roles) - {'base'}
        parallel += len(skills) > 1
        alive += f['alive']
        for k in skills:
            active[k] += roles.count(k)
            entries.setdefault(k, i)
        if keep:
            prefix.append((f['prefix']+f['obs'], tuple(roles), tuple(commands)))
    equal((action.hexdigest(), entries, parallel), (t['actions_sha256'], t['entries'], t['parallel_steps']),
          where + '/commands and roles')
    active['base'] = alive - sum(active.values())
    check(active == Counter(t['skill_step_counts']) and alive == t['total_alive_agent_steps'] ==
          sum(t['guide_counts'].values()), where + '/agent-step accounting')
    return prefix


class Ledger:
    """Resolve logical conditions into content-addressed jobs, once per physical job."""
    def __init__(self, panels, excluded, keep_tags):
        self.panels, self.excluded, self.keep_tags = panels, excluded, keep_tags
        self.jobs, self.starts, self.first = {}, {}, {}
        self.data, self.tests, self.dev = {}, {}, {}
        self.prefixes = {}

    def submit(self, s, base, lib, program, kind, name):
        job = dict(seed=int(s), base=base, kind=kind, plan=program,
                   lib={q['skill']: lib[q['skill']] for q in program})
        if kind == 'train':
            job.update(round=name, learner=str(name))
        else:
            job.update(panel=name, panel_hash=self.panels[name]['sha256'])
        tag = f's{s}_{kind}_{name}_{digest(job)[:16]}'
        job['tag'] = tag
        if tag in self.jobs:
            equal(self.jobs[tag], job, 'job collision ' + tag)
            return tag
        self.jobs[tag] = job
        root = RUN/'jobs'/tag
        equal(load(root/'job.json'), job, tag + '/job.json')
        checksum, signature = sha(root/'result.json'), digest(job)
        equal(load(root/'ok.json'), dict(code=0, sha=checksum, job=signature), tag + '/exit receipt')
        r = load(root/'result.json')
        equal(r['job_sha'], signature, tag + '/signature')
        check(Path(r['journal']).resolve().is_relative_to(root.resolve()), tag + '/journal path')
        if kind == 'train':
            self.data[tag] = verify_training(r, job, self.excluded, self.first)
        else:
            self.data[tag] = self.verify_eval(r, job)
        dst = self.tests if kind == 'test' else self.dev
        dst[tag] = dict(sha=checksum, job=signature, n=r.get('n', 0), steps=sum(r['steps'].values()))
        return tag

    def verify_eval(self, r, job):
        tag, name = job['tag'], job['panel']
        panel, episodes = self.panels[name], r['episodes']
        n = panel['n_episodes']
        equal((r['n'], len(episodes), r['panel_sha256']), (n, n, panel['sha256']), tag + '/panel')
        native(r, 'steps', job['kind']+'_eval', 16, sum(e['ep_len'] for e in episodes))
        keep = tag in self.keep_tags
        rows, prefixes = [], []
        for i, (c, e) in enumerate(zip(panel['cases'], episodes)):
            where = f'{tag}/{i}'
            t = e['planner_telemetry']
            case, game, start = e['case_id'], e['seed'], e['initial_state_hash']
            layout, cell, roster = e['spec_meta']['spawn_kind'], t['opening_cell'], t['roster']
            check(e['strict_restart'] is True and e['won'] in (0, 1) and len(start) == 64, where + ' restart')
            equal((i, case, game, layout), (e['ep_idx'], c['case_id'], c['seed'], c['geometry']), where + '/case')
            team = c['reset_config']['team_gen']['ally_team']
            code = ''.join(str(team.count(unit))+unit[0] for unit in ('stalker', 'zealot', 'colossus') if unit in team)
            equal(roster, code, where + '/roster')
            opening = (game, start, cell, roster, layout)
            equal(opening, self.starts.setdefault((name, case), opening), where + '/pairing across seeds')
            counts = t['skill_step_counts']
            check(counts.keys() <= {'base', *job['lib']}, where + ' unassigned skill')
            frames = verify_trace(t, e['ep_len'], where, keep)
            if keep:
                prefixes.append(frames)
            rows.append((game, start, e['won'], e['ep_len'], t['actions_sha256'], cell, roster,
                         *(counts.get(k, 0) for k in SKILLS), t['parallel_steps'], tag, layout))
        if keep:
            self.prefixes[tag] = prefixes
        wins = [row[2] for row in rows]
        equal((r['outcomes'], r['wins']), (wins, sum(wins)), tag + '/outcomes')
        return rows

    def pair(self, a, b):
        x, y = self.data[a], self.data[b]
        check(len(x) == len(y), 'inconsistent development panel')
        delta = [u[2]-v[2] for u, v in zip(x, y)]
        return dict(n=len(x), wins=sum(u[2] for u in x), saved=delta.count(1), lost=delta.count(-1),
                    net=sum(delta), changed=sum(u[4] != v[4] for u, v in zip(x, y)))


def rules(task, key):
    return [dict(r, skill=key) for r in task['rules']]


def executable(task):
    return {k: task[k] for k in ('sample', 'rules', 'reward')}


def train_arm(book, s, arm, d, base, origin, pre, answers, calls, used):
    lib, train, history, exposure, keys = {}, {}, [], [], []
    prev, feedback = [], origin['diagnosis']
    dev = [origin['sources']['base']]
    for rnd, k in enumerate(SKILLS, 1):
        w = f'{s}/{arm}/{k}'
        branch = 'forecast' if rnd == 1 or arm in 'AB' else 'adaptive' if rnd == 2 else arm
        need = f'demand_s{s}_{branch}_{rnd}'
        plan = f"deploy_s{s}_{'common' if rnd == 1 else arm}_{rnd}"
        keys.extend(['survey_'+need, need, 'survey_'+plan, plan, 'select_'+plan])
        task, proposal, selection = answers[need], answers[plan], answers['select_'+plan]
        solo = rules(task, k)
        teacher = prev if arm in 'BD' else []
        train_tag = book.submit(s, base, {**lib, k: dict(task=task)}, solo+teacher, 'train', rnd)
        equal(load(d/f'{arm}_r{rnd}_job.json'), dict(training=book.jobs[train_tag], call=need,
              feedback=digest(feedback if arm in 'CD' else origin['diagnosis'])), w + '/training treatment')
        result = book.data[train_tag]
        st = result['stats']
        lib[k] = dict(task=task, **result['snapshot'])
        train['train'+k] = train_tag
        options = dict(base=[], old=prev, solo=solo, new=solo+prev, backfill=prev+solo,
                       p=proposal['p'], q=proposal['q'])
        tags = {name: book.submit(s, base, lib, prog, 'dev', EXP) for name, prog in options.items()}
        for name in ('old', 'new'):
            tags['unit_'+name] = book.submit(s, base, lib, options[name], 'dev', f'confirm{rnd}_128')
        dev.extend(tags.values())
        saved = load(d/f'{arm}_plan{rnd}.json')
        equal((saved['call'], saved['training'], saved['sources']), (plan, train, tags), w + '/visible evidence')
        choice = selection['choice']
        check(choice in options, f'{w}: untested choice {choice}')
        program = options[choice]
        unit = book.pair(tags['unit_new'], tags['unit_old'])
        actual = book.pair(tags[choice], tags['old'])
        feedback = saved['feedback']
        equal((feedback['actual_deployment'], feedback['selected'], feedback['coverage'], feedback['hypothesis'],
               feedback['unit']['groups']['all'], feedback['paired_change']['groups']['all']),
              (program, choice, st, selection, unit, actual), w + '/propagated feedback')
        h = dict(skill=k, previous=prev, plan=program, replan=proposal, selection=selection, choice=choice,
                 unit=unit, from_prior=actual, active=feedback['unit']['active_unit'])
        equal(saved['history'], h, w + '/selected option')
        history.append(h)
        actual_task, forecast = executable(task), executable(pre[rnd-1])
        changed = sorted(f for f in actual_task if actual_task[f] != forecast[f])
        old = [q for q in program if q['skill'] != k]
        retained = {x: st.get('retained_'+x, 0) for x in SKILLS[:rnd-1]}
        check({x for x, n in retained.items() if n} <= {q['skill'] for q in teacher}, w + ' unauthorized exposure')
        exposure.append(dict(train_job=train_tag, demand=need, choice=choice, changed_fields=changed,
                             old_plan_changed=old != prev, assigned_old=sorted({q['skill'] for q in teacher}),
                             retained=retained, agent_steps=st['active'], updates=st['updates'],
                             inactive=bool(st['inactive']), parallel=st['parallel'], unit=unit, from_prior=actual))
        prev = program
    equal(load(d/f'{arm}_final.json'), dict(lib=lib, plan=prev, history=history), f'{s}/{arm}/final')
    check(len(set(keys)) == len(keys) == 15, f'{s}/{arm}: calls')
    used.update(keys)
    costs = dict(steps=450000+sum(book.dev[t]['steps'] for t in train.values()),
                 dev_games=sum(book.dev[t]['n'] for t in dev), dev_steps=sum(book.dev[t]['steps'] for t in dev),
                 tokens={k: sum(calls[name]['usage'][k] for name in keys) for k in ('input_tokens', 'output_tokens')})
    equal((costs['steps'], costs['dev_games']), (1000000, 4992), f'{s}/{arm}/budget')
    return dict(plan=prev, lib=lib), history, exposure, costs


def reconstruct(book, calls, answers):
    used, models, bindings, trials = set(), {}, {}, {}
    costs, picks, histories = {}, {}, {}
    for s in SEEDS:
        d = RUN/'seeds'/('s'+s)/'decisions'
        base = models[s] = base_model(s, book.excluded)
        origin = load(d/'initial.json')
        initial = book.submit(s, base, {}, [], 'dev', EXP)
        equal((origin['base'], origin['sources']), (base, dict(base=initial)), s + '/initial')
        pre = [answers[f'demand_s{s}_forecast_{r}'] for r in SKILLS]
        equal(load(d/'precommit.json'), pre, s + '/precommit')
        plans, costs[s], picks[s], histories[s] = {}, {}, {}, {}
        for arm in ARMS:
            plans[arm], histories[s][arm], picks[s][arm], costs[s][arm] = train_arm(
                book, s, arm, d, base, origin, pre, answers, calls, used)
            equal(histories[s][arm][0], histories[s]['A'][0], s + '/common round one')
        final, lib = plans['D']['plan'], plans['D']['lib']
        r1, r2 = [h['plan'] for h in histories[s]['D'][:2]]
        controls = dict(r1=r1, r2=r2, add_only=rules(lib['3']['task'], '3')+r2)
        for label, remove in [('drop1', '1'), ('drop2', '2'), ('old_only', '3')]:
            controls[label] = [q for q in final if q['skill'] != remove]
        plans.update({k: dict(plan=v, lib=lib) for k, v in controls.items()})
        plans['base'] = dict(lib={}, plan=[])
        equal(load(d.parent/'plans.json'), plans, s + '/policies and ordered controls')
        bindings[s] = sha(d.parent/'plans.json')
        trials[s] = plans
        print('verified training, choices and plans', s, flush=True)
    equal(sorted(used), sorted(calls), 'accepted call coverage')
    dev = dict(calls=calls, checks=book.dev, costs=costs, plans=bindings,
               decisions={str(f.relative_to(RUN)): sha(f) for f in RUN.glob('seeds/s*/decisions/*.json')})
    equal(load(RUN/'dev_audit.json'), dev, 'development audit')
    index = {}
    for panel, names in GROUPS.items():
        index[panel] = {}
        for s in SEEDS:
            mapping = {}
            for arm in names:
                policy = trials[s][arm]
                mapping[arm] = book.submit(s, models[s], policy['lib'], policy['plan'], 'test', panel)
            index[panel][s] = mapping
        print('verified physical test jobs', panel, flush=True)
    return costs, picks, histories, index


def checked_rows(reader, rows):
    equal(next(reader), HEADER, 'paired.csv header')
    for line, values in enumerate(reader, 2):
        key = tuple(values[:4])
        check(key in rows, f'paired.csv:{line} unexpected or duplicate row {key}')
        i, record = rows.pop(key)
        equal(values[4:], list(map(str, record)), f'paired.csv:{line}/{key}')
        yield key, i, dict(won=int(values[6]), actions=values[8], cell=values[9], roster=values[10],
                           steps=tuple(map(int, values[11:14])), parallel=int(values[14]), spawn=values[16])
    if rows:
        raise ValueError(f'missing {len(rows)} logical rows, first {next(iter(rows))}')


def paired_rows(book, index):
    """CSV order is irrelevant. Score in manifest order after checking every field."""
    rows = {}
    for name, table in index.items():
        for s, mapping in table.items():
            for arm, tag in mapping.items():
                for i, c in enumerate(book.panels[name]['cases']):
                    rows[(name, s, arm, c['case_id'])] = (i, book.data[tag][i])
    logical = len(rows)
    equal(logical, 57344, 'logical pairing count')
    by_arm = {p: {s: {a: [None]*len(book.panels[p]['cases']) for a in arms}
                  for s in SEEDS} for p, arms in GROUPS.items()}
    with (RUN/'paired.csv').open(newline='', encoding='utf8') as f:
        for (panel, seed, arm, _), i, row in checked_rows(csv.reader(f), rows):
            by_arm[panel][seed][arm][i] = row
    return by_arm, logical


def signs(numbers):
    """Exact two-tailed randomization via grouped binomial multiplicities."""
    values = list(map(int, numbers))
    tail = abs(sum(values))
    dist = {0: 1}
    for weight, number in Counter(abs(x) for x in values if x).items():
        after = Counter()
        for i in range(number+1):
            shift, ways = (2*i-number)*weight, math.comb(number, i)
            for value, count in dist.items():
                after[value+shift] += ways*count
        dist = after
    return sum(count for x, count in dist.items() if abs(x) >= tail) / sum(dist.values())


def crossed(x):
    """Resample rows and columns independently, using the registered draw stream."""
    seeds, n = x.shape
    rng = np.random.default_rng(20261218)
    estimates = np.empty((100, 500))
    for batch in estimates:
        rows = rng.integers(seeds, size=(500, seeds))
        cols = rng.integers(n, size=(500, n))
        selected_totals = np.take_along_axis(x[rows].sum(axis=1), cols, axis=1)
        batch[:] = selected_totals.sum(axis=1) / (seeds*n) * 100
    return np.quantile(estimates, [.025, .975]).round(5).tolist()


def holm(values):
    # Closed testing with Bonferroni local tests gives Holm-adjusted probabilities.
    out = dict.fromkeys(values, 0.0)
    for n in range(1, len(values)+1):
        for subset in itertools.combinations(values, n):
            p = min(1.0, n*min(values[k] for k in subset))
            for k in subset:
                out[k] = max(out[k], p)
    return out


def effects(y, main):
    comparisons = [*PRIMARY, 'B-A', 'C-A', 'D-base', 'r1-base']
    if main:
        comparisons.extend(['D-r2', 'D-add_only', 'D-old_only', 'old_only-r2', 'add_only-r2', 'D-drop1', 'D-drop2'])
    deltas = {pair: y[a]-y[b] for pair in comparisons for a, b in [pair.split('-')]}
    deltas['(D-B)-(C-A)'] = y['D']+y['A']-y['B']-y['C']
    if main:
        deltas['(D-old_only)-(add_only-r2)'] = y['D']+y['r2']-y['old_only']-y['add_only']
    stats = {}
    for label, x in deltas.items():
        net = x.sum(axis=1).tolist()
        value = dict(n=int(x.size), net=sum(net), mean_pp=round(sum(net)/x.size*100, 5), ci95_pp=crossed(x),
                     positive=sum(v > 0 for v in net), seed_net=net, seed_sign_p=signs(net),
                     conditional_sign_flip_p=signs(x.sum(axis=0)))
        if label in comparisons:
            value.update(saved=int((x == 1).sum()), lost=int((x == -1).sum()))
        stats[label] = value
    if main:
        adjusted = holm({k: stats[k]['conditional_sign_flip_p'] for k in PRIMARY})
        for k, p in adjusted.items():
            stats[k]['holm_p'] = p
    return stats


def matched_changes(before, after):
    roles = actions = both = 0
    for left, right in zip(before, after, strict=True):
        moved = diverged = False
        for (head, u, x), (other, v, y) in zip(left, right):
            if head != other:
                break
            moved |= u != v
            if x != y:
                diverged = True
                break
        roles += moved
        actions += diverged
        both += moved and diverged
    return dict(matched_role_change=roles, matched_action_change=actions, matched_both=both)


def arm_activity(rows):
    steps = np.array([r['steps'] for r in rows], dtype=int)
    used = steps > 0
    return dict(activated=int(used.any(axis=1).sum()), parallel=sum(r['parallel'] > 0 for r in rows),
                agent_steps=dict(zip(SKILLS, steps.sum(axis=0).tolist())),
                coactive={k: int((used[:, i-1] & used[:, i]).sum()) for i, k in enumerate(SKILLS) if i},
                **dict(zip(SKILLS, used.sum(axis=0).tolist())))


def panel_scores(name, table, book, index):
    main = name == MAIN
    y = {a: np.asarray([[r['won'] for r in table[s][a]] for s in SEEDS], dtype=np.int16)
         for a in GROUPS[name]}
    scores = {s: {a: int(x[i].sum()) for a, x in y.items()} for i, s in enumerate(SEEDS)}
    usage, strata, exposure = {}, {}, {}
    for s, arms in table.items():
        exposure[s] = {a: arm_activity(arms[a]) for a in ARMS}
        d = arms['D']
        changes = {a: sum(u['actions'] != v['actions'] for u, v in zip(d, team)) for a, team in arms.items()}
        info = dict(exposure[s]['D'], changed=changes['base'], changed_vs_D=changes)
        if main:
            pairs = list(zip(arms['old_only'], arms['r2']))
            check(all(not l['steps'][2] and not r['steps'][2] for l, r in pairs), 'skill 3 in old-only control')
            info['old_only_vs_r2'] = dict(
                matched_changes(*(book.prefixes[index[s][a]] for a in ('r2', 'old_only'))),
                changed=sum(l['actions'] != r['actions'] for l, r in pairs),
                changed_active_set=sum(any(bool(i) != bool(j) for i, j in zip(l['steps'], r['steps'])) for l, r in pairs),
                saved=sum(l['won'] > r['won'] for l, r in pairs), lost=sum(l['won'] < r['won'] for l, r in pairs))
        usage[s] = info
        for i, row in enumerate(d):
            keys = [row['spawn'], row['cell'], row['roster'], row['roster']+'_'+row['spawn']]
            for key in keys:
                group = strata.setdefault(key, {})
                for a in COMMON:
                    win = arms[a][i]['won']
                    group.setdefault(a, Counter()).update(n=1, wins=win, saved=int(row['won'] > win),
                                                          lost=int(row['won'] < win))
    summary = dict(n=int(y['D'].size), totals={a: int(x.sum()) for a, x in y.items()},
                   scores=scores, usage=usage, strata=strata, stats=effects(y, main))
    return summary, exposure


def mechanism(book, usage, picks, histories):
    mechanisms, chain, redeploy = {}, {}, {}
    for s in SEEDS:
        d = usage[s]
        rows, links = [], []
        for i, k in enumerate(SKILLS):
            x = picks[s]['D'][i]
            history = histories[s]['D'][i]
            tag = x['train_job']
            job, st = book.jobs[tag], book.data[tag]['stats']
            task = job['lib'][k]['task']
            forecast = book.jobs[picks[s]['A'][i]['train_job']]['lib'][k]['task']
            prev = str(i)
            prior_count = d.get(prev, 0)
            prior_steps = x['retained'].get(prev, 0)
            linked = bool(i and prior_steps and d[k] and prior_count and x['changed_fields']
                          and not x['inactive'] and not picks[s]['D'][i-1]['inactive'])
            if linked:
                links.append(i+1)
            rows.append(dict(history, task=task, stats=st, train_job=tag, precommit=executable(forecast),
                             executable=executable(task), changed_fields=x['changed_fields'],
                             different_spec=bool(x['changed_fields']), old_plan_changed=x['old_plan_changed'],
                             retained_previous_agent_steps=prior_steps, current_after_previous_frames=st.get('after_'+prev, 0),
                             parallel_with_previous_frames=st.get('parallel_'+prev, 0), test_active=d[k],
                             previous_test_active=prior_count, both_same_game=d['coactive'].get(k, 0), loop=linked))
        mechanisms[s], chain[s] = rows, links
        changed = rows[-1]['old_plan_changed']
        redeploy[s] = dict(d['old_only_vs_r2'], old_plan_changed=changed,
                           behavior_changed=changed and d['old_only_vs_r2']['changed'] > 0)
    return mechanisms, chain, redeploy


def verdict(stats, chain):
    passed = {name: stats[name]['holm_p'] < .05 and stats[name]['ci95_pp'][0] > 0
              and stats[name]['positive'] >= 6 for name in PRIMARY}
    loops = [s for s in SEEDS if chain[s]]
    return dict(primary_pass=passed, co_primary=all(passed.values()), loop_seeds=loops,
                supported=all(passed.values()) and len(loops) >= 2)


def exposure_summary(training, test_usage):
    """Logical counts across seeds, including zero-activation and aliased training jobs."""
    out = {}
    for a in ARMS:
        out[a] = {}
        for i, k in enumerate(SKILLS):
            rr = [training[s][a][i] for s in SEEDS]
            out[a][k] = dict(
                choices=Counter(x['choice'] for x in rr),
                distinct_training_jobs=len({x['train_job'] for x in rr}),
                changed_task_seeds=sum(bool(x['changed_fields']) for x in rr),
                inactive_seeds=sum(x['inactive'] for x in rr),
                assigned_old_seeds=sum(bool(x['assigned_old']) for x in rr),
                retained_old_seeds=sum(any(x['retained'].values()) for x in rr),
                retained_previous_seeds=sum(x['retained'].get(str(i), 0) > 0 for x in rr),
                retained_old_agent_steps=sum(sum(x['retained'].values()) for x in rr),
                active_agent_steps=sum(x['agent_steps'] for x in rr),
                test_active_games={p: sum(test_usage[p][s][a][k] for s in SEEDS) for p in GROUPS})
    return out


def audit():
    guard()
    hashes = {k: sha(RUN/k) for k in HASHES}
    check_manifests()
    lock = load(RUN/'test_lock.json')
    equal(load(RUN/'tests_complete.json'), dict(n=len(lock['jobs']), sha=hashes['test_lock.json']), 'completion')
    equal((lock['dev_sha'], lock['code_sha']), (hashes['dev_audit.json'], hashes['study.sha256']), 'seal')
    keep = {lock['index'][MAIN][s][arm] for s in SEEDS for arm in ('r2', 'old_only')}
    book = Ledger(*read_panels(), keep)
    calls, answers = read_calls()
    costs, training, histories, index = reconstruct(book, calls, answers)
    equal(lock['index'], index, 'test index, including logical aliases')
    equal(sorted(lock['jobs'], key=lambda j: j['tag']), [book.jobs[k] for k in sorted(book.tests)], 'unique test jobs')
    equal(sorted(p.parent.name for p in (RUN/'jobs').glob('s*/job.json')), sorted(book.jobs), 'physical job coverage')
    grouped, logical = paired_rows(book, index)
    panels, test_usage = {}, {}
    for name, rows in grouped.items():
        panels[name], test_usage[name] = panel_scores(name, rows, book, index[name])
    mechanisms, chain, redeploy = mechanism(book, panels[MAIN]['usage'], training, histories)
    decision = verdict(panels[MAIN]['stats'], chain)
    steps, incomplete = physical()
    final = dict(panels=panels, main=MAIN, secondary=OTHER, seeds=list(SEEDS), chain=chain, mechanisms=mechanisms,
                 redeploy=redeploy, tests=book.tests, costs=costs, llm_calls=len(calls),
                 unreported=sum(v['reported'] is None for v in calls.values()), physical_including_preflight=steps,
                 incomplete_journals=incomplete, lock_sha=hashes['test_lock.json'], **decision)
    equal(load(RUN/'results.json'), final, 'results.json')
    counts = {kind: Counter() for kind in ('train', 'dev', 'test')}
    for tag, receipt in {**book.dev, **book.tests}.items():
        kind = book.jobs[tag]['kind']
        episodes = book.data[tag]['stats']['episodes'] if kind == 'train' else receipt['n']
        counts[kind].update(jobs=1, episodes=episodes, steps=receipt['steps'])
        if kind == 'train':
            counts[kind]['truncated'] += book.data[tag]['stats']['archived_truncated']
    output = dict(hashes=hashes, verifier_sha256=sha(__file__), jobs=len(book.tests),
                  raw=counts['test']['episodes'], logical=logical, physical=counts, panels=panels,
                  train_exposure=training, test_exposure=test_usage, exposure=exposure_summary(training, test_usage),
                  chain=chain, redeploy=redeploy,
                  costs=costs, llm_calls=len(calls), unreported=final['unreported'], incomplete_journals=incomplete,
                  physical_including_preflight=steps, **decision)
    equal({k: sha(RUN/k) for k in HASHES}, hashes, 'files changed while auditing')
    guard()
    pending = OUT/'rechecked.pending'
    pending.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n', encoding='utf8')
    pending.replace(OUT/'rechecked.json')
    print(f"Verified {len(book.tests)} physical tests, {output['raw']} raw episodes, {logical} logical rows.")
    print(json.dumps(decision, sort_keys=True))


def self_test():
    """Exercise matched statistics, exposure, activation gates and failure paths entirely in memory."""
    import io
    from unittest.mock import patch
    for markers in (['running'], ['0', '1']):
        with patch.object(Path, 'is_file', return_value=True), patch.object(Path, 'read_text', side_effect=markers):
            try:
                guard()
            except ValueError:
                pass
            else:
                raise AssertionError('incomplete run was accepted')
    cases = {(MAIN, '5100', 'D', f'case{i}'): (i, [100+i, 'hash', i, 7, 'actions', 'cell', '2s3z',
                                                        1, 2, 3, 1, 'tag', 'reflect']) for i in (0, 1)}
    a, b = [[*key, *map(str, record)] for key, (_, record) in cases.items()]
    rows = list(checked_rows(iter([HEADER, b, a]), cases.copy()))
    equal([(i, row['won']) for _, i, row in rows], [(1, 1), (0, 0)], 'reordered starts')
    for bad in ([a], [a, a], [a, [*b[:6], '0', *b[7:]]]):
        try:
            list(checked_rows(iter([HEADER, *bad]), cases.copy()))
        except ValueError:
            pass
        else:
            raise AssertionError('missing, duplicate or changed paired row was accepted')
    for values in ([0]*4, [3, 1, -1, 2, 0, -1, 4], [2, 2, 2, 2], [1, -2, 1]):
        totals = [sum(x*z for x, z in zip(values, choices))
                  for choices in itertools.product((-1, 1), repeat=len(values))]
        equal(signs(values), sum(abs(t) >= abs(sum(values)) for t in totals)/len(totals), 'exact flip')
    equal(holm(dict(a=.02, b=.01, c=.01, d=.9)), dict(a=.04, b=.04, c=.04, d=.9), 'Holm with ties')
    x = np.array([[1, 2, -1], [0, -2, 1]], dtype=np.int16)
    rng = np.random.default_rng(20261218)
    oracle = []
    for _ in range(100):
        i = rng.integers(2, size=(500, 2))
        j = rng.integers(3, size=(500, 3))
        oracle.extend(x[i[:, :, None], j[:, None, :]].mean(axis=(1, 2))*100)
    equal(crossed(x), np.percentile(oracle, [2.5, 97.5]).round(5).tolist(), 'bootstrap oracle')
    y = {a: np.zeros((8, 4), dtype=int) for a in GROUPS[MAIN]}
    for k in ('A', 'D', 'r2'):
        y[k][:] = 1
    stats = effects(y, True)
    equal((stats['(D-B)-(C-A)']['net'], stats['(D-old_only)-(add_only-r2)']['net'],
           stats['D-A']['net'], stats['D-r1']['saved']), (64, 64, 0, 32), 'crossed contrasts')
    positive = {k: dict(ci95_pp=[.1, .2], positive=6, holm_p=.049) for k in PRIMARY}
    links = dict.fromkeys(SEEDS, [])
    links[SEEDS[0]] = [2, 3]
    check(not verdict(positive, links)['supported'], 'two loops in a single seed')
    links[SEEDS[1]] = [2]
    check(verdict(positive, links)['supported'], 'two distinct loop seeds')
    positive['D-C']['holm_p'] = .05
    check(not verdict(positive, links)['supported'], 'boundary p')
    empty = hashlib.sha256(b'').hexdigest()[:16]
    commands = [1]*5
    sha_actions = hashlib.sha256(struct.pack('<5q', *commands)).hexdigest()
    f = dict(step=0, avail=[2]*5, roles=['1', '2', 'base', 'base', 'base'], commands=commands,
             alive=4, prefix=empty, obs='0'*16)
    t = dict(total_episode_steps=1, final=dict(step=1), trace=[f, dict(commands=[], roles=[])],
             parallel_steps=1, entries={'1': 0, '2': 0}, actions_sha256=sha_actions, total_alive_agent_steps=4,
             skill_step_counts={'1': 1, '2': 1, 'base': 2}, guide_counts={'stop': 4})
    verify_trace(t, 1, 'synthetic evaluation', True)
    packed = zlib.compress(json.dumps(t['trace'], separators=(',', ':')).encode())
    block = packed + zlib.compress(b'obs')
    entries = [dict(env=i, i=i, steps=1, win=True, start=i, reset=0, size=len(block), json_bytes=len(packed),
                    offset=i*len(block), sha=hashlib.sha256(block).hexdigest(), entries=t['entries'], parallel_steps=1)
               for i in range(8)]
    rec = dict(archive=dict(workers=8, episodes=entries, path='synthetic', sha=hashlib.sha256(block*8).hexdigest()),
               stats=dict(episodes=8, wins=8, active=8, agents=8, steps=8, archived_steps=8, archived_episodes=8,
                          resets=16, frames=8, parallel=8, active_episodes=8, retained_1=8, parallel_1=8),
               resets=[['first', 'second'] for _ in range(8)])
    j = dict(tag='synthetic', learner='2', lib={'1': {}, '2': {}})
    with patch.object(Path, 'open', return_value=io.BytesIO(block*8)):
        exposure_archive(rec, j, 8)
    commands[0] = 0
    try:
        verify_trace(t, 1, 'invalid synthetic command', False)
    except ValueError:
        pass
    else:
        raise AssertionError('illegal command was not rejected')
    before = [[('ok', 1, 1), ('changed', 1, 1)], [('initial', 1, 1)]]
    after = [[('ok', 1, 2), ('changed', 2, 2)], [('other', 2, 2)]]
    equal(matched_changes(before, after), dict(matched_role_change=0, matched_action_change=1, matched_both=0),
          'ignore post-divergence changes')
    print('Synthetic checks passed. No run artifacts accessed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='use synthetic data only')
    if parser.parse_args().self_test:
        self_test()
    else:
        audit()
