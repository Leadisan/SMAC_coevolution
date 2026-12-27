"""Common starting capability from each matching V11 replicate's first training round."""
from paper_coev.coev_v11.common import DIR as V11, run_dir
from paper_coev.coev_v11.contracts import CELLS
from paper_coev.coev_v11.policy import Option, DIM
from .common import read, digest, sha, require


class FrozenOpening(Option):
    """The inherited network uses only the original 32 channels of V13's public features."""
    def forward(self, x, p):
        return super().forward(x[..., :DIM], p)


def inputs(s):
    """Hashable inputs, restricted to the original first round. No later deployments."""
    root = run_dir(s - 2000) / 'decisions'
    f = root / 'full_r1_job.json'
    job = read(f)['training']
    d = V11 / 'jobs' / job['tag']
    return (f, root / 'full_plan1.json', d / 'job.json', d / 'ok.json', d / 'result.json', d / 'late.pt')


def reference(s):
    """Unmodified network metadata and native routing for direct V11 parity checks."""
    source, decision, executed, receipt, result, model = inputs(s)
    j = read(source)['training']
    plan = read(decision)['history']['plan']
    r = read(result)
    snap = r['snapshots']['late']
    require(j == read(executed) and j['seed'] == s - 2000 and j['round'] == 1
            and j['learner'] == 'M' and j['kind'] == 'train' and digest(j) == r['job_sha']
            and read(receipt) == dict(code=0, job=digest(j), sha=sha(result)),
            'invalid opening training receipt')
    require(r['old_unchanged'] and snap['ckpt'] == str(model) and sha(model) == snap['sha']
            and r['steps']['skill_train'] == snap['steps'] == 183336, 'opening actor drift')
    require(set(plan) == set(CELLS) and all(k in ('', 'M') for k in plan.values()),
            'invalid first-round deployment')
    return {'M': dict(task=j['lib']['M']['task'], **snap)}, plan


def initial(s):
    """One ordinary rule selects the native mask. New programs can edit or omit it."""
    actors, plan = reference(s)
    item = actors['M']
    task = item['task']
    require(task['target'] == 'shared' and task['anchor'] == 'rear', 'unexpected opening feature semantics')
    rule = dict(when=[dict(x='warm', op='=', v=1)], until=[], rank='hp', high=False,
                limit=5, duration=200, once=False, latch=False, anchor='rear', target='shared')
    release = ('Also bypass any unit with a legal attack and rear slot distance <3.4 at that step.'
               if task['release'] == 'shooters' else 'Keep assigned units together until team release.')
    handoff = ('In warm_cells, use live allies until duration or fewer than three remain. '
               'Gathered means at least min(4,alive) within 3.4 of their rear slots, none beyond 7. '
               'Release permanently when gathered and either shooters >= handover or gathered for '
               'wait consecutive steps. ' + release)
    description = dict(name=task['name'], handoff=handoff, rules=[rule], metric='cohesion',
                       warm_cells=[c for c in CELLS if plan[c] == 'M'],
                       warm_settings={k: task[k] for k in ('duration', 'release', 'handover', 'wait')},
                       origin='Inherited frozen PPO opening policy.')
    lib = {'1': dict(item, task=description, legacy=dict(seed=s-2000, task=task, plan=plan))}
    return lib, [dict(rule, skill='1')]
