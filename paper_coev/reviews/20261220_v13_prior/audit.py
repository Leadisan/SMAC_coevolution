"""Independent readback of closed jobs only. Run .venv-coevolution/bin/python -B <this file>."""
from collections import Counter, defaultdict
import gzip, hashlib, importlib.util, json, math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
ART = ROOT/'artifacts'
G = ART/'protoss95_glm_20261125/trials'
FOUR = ART/'curriculum_20261120/group'
DUAL = ART/'dual_track_20261122/protoss'


def read(f): return json.loads(f.read_bytes())
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def module(f):
    spec = importlib.util.spec_from_file_location(f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pair(stats, a, b):
    stats.update(n=1, wins=int(a), ref=int(b), saved=int(a>b), lost=int(a<b))


def telemetry(f, r):
    trace = f.parent/'trace.jsonl.gz'
    assert sha(trace) == r['trace_sha']
    with gzip.open(trace) as stream:
        frames = list(map(json.loads, stream))
    assert len(frames) == r['episode']['steps'] and frames[-1]['done']
    return frames


def tree4():
    q = read(FOUR/'scale_4.json')
    assert q['tree_sha'] == sha(FOUR/'tree_4.json')
    cnt = Counter()
    for c in q['cases']:
        pair(cnt, c['candidate']=='win', c['original']=='win')
        cnt.update(trigger=int(c['arm'] is not None), relay=int(c['arm']=='relay'),
                   moved=int(c['relay_steps']>0), changed=int(c['changed_steps']>0))
    assert len({c['seed'] for c in q['cases']}) == 300
    return dict(count=cnt, sha=q['tree_sha'], tree=read(FOUR/'tree_4.json')['tree'])


def historical(tree):
    """Re-run group binding on rounded recorded states. Later modules may override a proposal."""
    arms = ('k_kiteafter','s2_len64')
    hashes = {a:sha(G/'arms'/f'{a}.json') for a in arms}
    conf = read(G/'arms'/'k_kiteafter.json')
    env = G/'manifests/nat1.json'
    manifest = sha(env)
    for f,h in conf['sources'].items():
        assert sha(ROOT/f) == h, f
    grp = module(FOUR/'group_policy.py')
    starts = read(env)['episodes']
    assert len(starts)==len({e['sc2_seed'] for e in starts})==2000
    counts = defaultdict(Counter)
    phase, proposal = Counter(), Counter()
    window = Counter()
    matched = {}
    for i, start in enumerate(starts, 1):
        eps = []
        for arm in arms:
            path = G/'games/nat1'/arm/f'{i:03d}'
            lock = read(path/'complete.json')
            f = path/str(lock['attempt'])/'result.json'
            r = read(f)
            assert sha(f)==lock['result'] and r['arm_sha']==hashes[arm] and r['manifest_sha']==manifest
            ep = r['episode']
            assert ep['complete'] and ep['sc2_seed']==start['sc2_seed']
            eps.append(ep)
            if arm == arms[0]:
                trace = telemetry(f,r)
        assert eps[0]['initial_state_sha256']==eps[1]['initial_state_sha256']
        xy = start['episode_config']['ally_start_positions']['item']
        wide = max(math.dist(a,b) for a in xy for b in xy)>6
        for domain in ('all', 'wide' if wide else 'tight'):
            pair(counts[domain], *(e['outcome']=='win' for e in eps))
        opening = [q for q in trace if q['tactic']['phase']=='muster']
        combat = next((j for j,q in enumerate(trace) if q['tactic']['phase']=='combat'),len(trace))
        assert len(opening)==combat
        if i <= 1000:
            matched[i] = (eps[0]['outcome']=='win',combat,[q['actions'] for q in opening])
        phase.update(muster=bool(opening), muster_pre_visible=bool(opening) and not opening[0]['visible_enemies'],
                     muster_attack=any(max(q['actions'])>=6 for q in opening),
                     muster_move_and_attack=any(max(q['actions'])>=6 and any(2<=a<=5 for a in q['actions']) for q in opening),
                     hold=any(q['tactic']['support']['held'] for q in trace),
                     hold_units=sum(len(q['tactic']['support']['held']) for q in trace))
        for q in trace:
            for u in q['tactic']['support']['held']:
                assert q['actions'][int(u[1:])]==1
        four_window(window,trace,True)
        option = grp.GroupSkill(4,tree)
        for q in trace:
            option.act_row(q, q['actions'])
            if option.ended: break
        if option.binding:
            proposal['trigger']+=1
            proposal[option.arm]+=1
            if option.arm == 'relay':
                b = option.binding
                move = next((e for e in option.events if e['mover']),None)
                if move:
                    q = trace[move['step']-1]
                    a, c, e = grp.index(b['front']), grp.index(b['cover']), 6+grp.index(b['primary'])
                    proposal.update(move=1, final_pair_agrees=int(q['actions'][a]==move['orders'][a] and q['actions'][c]==e))
    return dict(arms=hashes, manifest=manifest, counts=counts, phase=phase, four_window=window, replay4=proposal), matched


def takeover(matched):
    """Reproduce just the archived full-feature out-of-fold tree, never its in-sample illustration."""
    m = module(G/'r0_routability_nat1.py')
    rows, agreement, empty = m.collect(read(G/'logs/r0_nat1_outcomes.json'))
    assert len(rows)==1000 and empty['games']==0 and agreement['command_prefix']==2000
    names = sorted(rows[0]['features'].keys() | {k for r in rows for k in r['features']})
    x = np.array([[r['features'].get(k,np.nan) for k in names] for r in rows])
    for j,key in enumerate(names):
        if 'dist' in key or 'nearest' in key:
            x[np.isnan(x[:,j]),j] = 40.
    x = np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)
    g,z = [np.array([r['outcomes'][a] for r in rows],bool) for a in ['G','g22']]
    pg,pz = m.cross_validate(x,g,z,'tree',0)
    out = Counter()
    contact = defaultdict(Counter)
    folders = m.episode_folders(m.RUNS['g22'])
    for i,r in enumerate(rows):
        win, step, prefix = matched[i+1]
        assert win==g[i] and i+1==r['game']
        with np.load(folders[i]/'episode.npz',allow_pickle=False) as data:
            same = r['step']==step and data['actions'][:step].tolist()==prefix
        chosen = bool(pz[i]>pg[i]+1e-12)
        pair(out,z[i] if chosen else g[i],g[i])
        out.update(prefix_matches=int(same), to_g22=int(chosen), g22=int(z[i]), oracle=int(z[i] or g[i]))
        k = 'visible' if r['features']['visible_enemies'] else 'no_visible'
        for grp in (k,'zero' if not r['step'] else 'later'):
            pair(contact[grp],z[i] if chosen else g[i],g[i])
            contact[grp]['to_g22']+=int(chosen)
    saved = read(G/'logs/r0_routability_nat1.json')
    item, = [q for q in saved['results'] if q['features']=='全部' and '决策树' in q['model']]
    assert [out[k] for k in ['wins','to_g22','saved','lost']]==[item[k][0] for k in ['routed','to_g22','rescued','lost']]
    spawn = [k.startswith('spawn_') for k in names]
    s1,s2 = m.cross_validate(x[:,spawn],g,z,'tree',0)
    reset = Counter()
    for u,v,accept in zip(g,z,s2>s1+1e-12,strict=True):
        pair(reset,v if accept else u,u)
        reset['to_g22']+=int(accept)
    assert reset['wins']==900 and reset['to_g22']==276
    return dict(counts=out, timing=contact, features=len(names), repeats=item['repeats'],
                opening_features=sum(spawn), opening=reset)


def dispatch():
    by_seed = defaultdict(dict)
    for row in read(DUAL/'attribution_rows.json'):
        by_seed[row['seed']][row['arm']] = row
    s=Counter()
    for group in by_seed.values():
        assert len({r['initial'] for r in group.values()})==1 and len(group)==4
        prior, entry = group['giant_cover_switch'], group['dispatch']
        f = DUAL/entry['result_path']
        r=read(f)
        assert r['episode']['outcome']==entry['outcome'] and r['episode']['initial_state_sha256']==entry['initial']
        pair(s,entry['outcome']=='win',prior['outcome']=='win')
        trace = telemetry(f,r)
        first = next((q for q in trace if q['tactic'].get('held')),None)
        s.update(eligible=any(q['tactic'].get('offers') for q in trace), accepted=bool(first))
        if first:
            offer = first['tactic']['offers'][first['tactic']['held']]
            s.update(bound_unit=bool(offer['unit']),bound_target=bool(offer['target']))
    assert len(by_seed)==300
    return dict(counts=s,tree=read(DUAL/'tree.json')['tree'])


def four_window(cnt, trace, legacy):
    """First 4-alive joint-legal-target window. Counts include the next four command steps."""
    on = None
    stepped = covered = focus = assigned = duo = pair_with_option = False
    for j,q in enumerate(trace):
        if on is not None and j>=on+5: break
        if legacy:
            alive, actions = len(q['allies']), q['actions']
            legal = [sum(int(flag)<<i for i,flag in enumerate(row[6:])) for row in q['masks']]
            roles = ['base']*5
        else:
            alive, actions, legal, roles = q['alive'],q['commands'],q['legal'],q['roles']
        if alive!=4: continue
        if on is None:
            if not any(sum(bool(x & (1<<t)) for x in legal)>=2 for t in range(5)): continue
            on=j
        active = [k for k in roles if k!='base']
        assigned |= bool(active)
        duo |= len(set(active))>=2
        stepped |= sum(a>=2 and a<6 for a in actions)>0
        focus |= any(actions.count(a)>=2 for a in range(6,11))
        for a,i in enumerate(actions):
            if i<6:continue
            for b,k in enumerate(actions):
                if 2<=k<6 and legal[b] & (1<<(i-6)):
                    covered=True
                    pair_with_option |= roles[a]!='base' or roles[b]!='base'
    cnt.update(n=1, eligible=on is not None, any_move=stepped, focus=focus, move_cover=covered)
    if not legacy:
        cnt.update(assigned=assigned, duo=duo, move_cover_with_option=pair_with_option)


def v12_detail(extra, t, base):
    trace = t['trace'][:-1]
    four_window(extra['four_window'],trace,False)
    for q in trace:
        for i,k in enumerate(q['roles']):
            if k=='base':continue
            agent = ('stalker','zealot','colossus')[q['types'][i]]
            a = q['commands'][i]
            cnt = extra['units']
            cnt[agent]+=1
            cnt['option_steps']+=1
            if a>=6:
                target = q['meta']['targets'][i]
                cnt.update(attack=1, target_given=target>=0, follows=a-6==target,
                           joint_actual=q['commands'].count(a)>=2)
    if t['entries']:
        j=min(t['entries'].values())
        q,b = trace[j],base['trace'][j]
        assert (q['obs'],q['prefix'])==(b['obs'],b['prefix'])
        ids=[i for i,k in enumerate(q['roles']) if k!='base']
        different=[i for i in ids if q['commands'][i]!=b['commands'][i]]
        extra['onset'].update(active=1, changed=bool(different), changed_agents=len(different),
                              assigned_agents=len(ids), two_or_more=len(ids)>=2)
        if different:
            for i in different:
                extra['onset'][('stalker','zealot','colossus')[q['types'][i]]]+=1
        for i in ids:
            old, new = b['commands'][i], q['commands'][i]
            target = q['meta']['targets'][i]
            extra['onset'].update(attacking=new>=6, same_attack=new>=6 and old==new,
                                  aimed=target>=0 and new==6+target,
                                  already_aimed=target>=0 and new==old==6+target,
                                  changed_enemy=old>=6 and new>=6 and old!=new,
                                  cancel_attack=old>=6 and new<6, enter_attack=old<6 and new>=6)


def decisions(d,s,arm,plans):
    folder = d/'seeds'/f's{s}'/'decisions'
    final = read(folder/f'{arm}_final.json')
    for i,h in enumerate(final['history'],1):
        r=read(folder/f'{arm}_plan{i}.json')
        assert h==r['history']
        calls=[r['call']] if arm=='full' else [r['call'],'select_'+r['call']]
        for name in calls:
            ac=read(d/'calls'/name/'accepted.json')
            assert ac['model_requested']=='gpt-6.3-astra' and ac['effort']=='high'
            assert ac['answer']==h['selection' if name.startswith('select_') else 'replan']
            plans['calls'].update(audited=1,without_model_echo=ac['model_reported'] is None)
        if arm=='full':
            assert {k:(v if v!='base' else '') for k,v in h['replan']['deploy'].items()}==h['plan']
        else:
            assert h['selection']['choice']==h['choice']
            plans['choices'][f"round{i}_{h['choice']}"]+=1
    assert h['plan']==final['plan']
    if arm=='full':
        for cell,tasks in final['plan'].items():
            plans['cells'][cell+'_'+(tasks or 'base')]+=1
        for item in final['lib'].values():
            plans['target'][item['task']['target']]+=1
    else:
        for q in final['plan']:
            plans['target'][q['target']]+=1
            plans['anchor'][q['anchor']]+=1
            plans['conditions'].update({k:1 for k in {t['x'] for t in q['when']+q['until']}})
            plans['wide']['rules']+=1
            plans['wide']['explicit_diameter_gt6']+=int(any(x==dict(x='diameter',op='>',v=6) for x in q['when']))
    return final


def modern(ver):
    arm,control = ('full','precommit') if ver==11 else ('D','A')
    d=ROOT/'paper_coev/runs'/('bicoskill_v11_1m_s4100' if ver==11 else 'bicoskill_v12_1m_s5100')
    lock=read(d/'test_lock.json')
    digest=sha(d/'test_lock.json')
    assert (d/'main.exit').read_text().strip()=='0'
    assert read(d/'tests_complete.json')==dict(n=len(lock['jobs']),sha=digest)
    report=read(d/'results.json')
    assert report['lock_sha']==digest
    results, extra, plans = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    seed_evidence={}
    for s,tags in lock['index']['blind_512'].items():
        final=decisions(d,s,arm,plans)
        def load(a):
            p=d/'jobs'/tags[a]
            rec=report['tests'][tags[a]]
            assert read(p/'ok.json')==dict(code=0,sha=sha(p/'result.json'),job=rec['job'])
            assert rec['sha']==read(p/'ok.json')['sha']
            j=read(p/'job.json')
            assert j['kind']=='test' and j['panel']=='blind_512' and str(j['seed'])==s
            if a==arm:
                assert j['plan']==final['plan']
                assert all(q==final['lib'][k] for k,q in j['lib'].items())
            return read(p/'result.json')['episodes']
        counts=Counter()
        for e,b,r,a in zip(*(load(k) for k in [arm,'base','r1',control]),strict=True):
            assert len({(q['case_id'],q['seed'],q['initial_state_hash']) for q in (e,b,r,a)})==1
            t=e['planner_telemetry']
            wide=t['opening_cell'].startswith('wide')
            active=bool(t['entries'])
            idx=min(t['entries'].values(),default=-1)
            first=next((q for q in t['trace'] if q['step']==idx),None)
            assert active==(first is not None)
            changed=t['actions_sha256']!=b['planner_telemetry']['actions_sha256']
            pair(results['vs_base'],e['won'],b['won'])
            pair(results['vs_r1'],e['won'],r['won'])
            pair(results['vs_pre'],e['won'],a['won'])
            pair(counts,e['won'],a['won'])
            pair(results['wide' if wide else 'tight'],e['won'],b['won'])
            if active:
                n=sum(k!='base' for k in first['roles'])
                phase=('pre' if t['contact'] is None or idx<t['contact'] else 'at' if idx==t['contact'] else 'post')
                extra['timing'][phase]+=1
                extra['timing']['at_reset']+=int(idx==0)
                extra['team'][f'first_{n}']+=1
                extra['team'][f"unique_{len(t['entries'])}"]+=1
                extra['used'].update(t['entries'].keys())
                counts['pre']+=int(phase=='pre')
                extra['team']['parallel']+=int(t['parallel_steps']>0)
            for key in ['all','wide' if wide else 'tight']:
                extra[key].update(active=active, changed=changed, changed_inactive=changed and not active,
                                  units=t['total_alive_agent_steps'],
                                  option_steps=t['total_alive_agent_steps']-t['skill_step_counts'].get('base',0),
                                  edge_stops=sum(t['edge_stops'].values()))
            counts.update(active=active, changed=changed)
            if ver==12:v12_detail(extra,t,b['planner_telemetry'])
        seed_evidence[s]=counts
    assert results['vs_base']['n']==4096
    return dict(sha=digest, plans=plans, outcomes=results, traces=extra, seeds=seed_evidence)


if __name__=='__main__':
    data={}
    data['four']=tree4()
    data['G'], matched = historical(data['four']['tree'])
    data['r0']=takeover(matched)
    data['dispatch']=dispatch()
    for v in (11,12):data[f'v{v}']=modern(v)
    (OUT/'audit.json').write_text(json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
