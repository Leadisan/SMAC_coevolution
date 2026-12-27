"""Offline V6.2 snapshot. Run with python3 -B audit.py. No game, model or LLM calls."""
import csv
import hashlib
import heapq
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from paper_coev.protocol import validate_panel, assert_paired, digest

R = ROOT / 'paper_coev/runs/bicoskill_v62_coev_s1720'
P = ROOT / 'paper_coev/runs/bicoskill_v62_p0_s1710'
BB, FULL, GEN, SCOPE = 'backbone_base', 'bicoskill_v62_full', 'gen_eq_p3', 'gen_scoped_eq'
now = datetime.now().astimezone().isoformat(timespec='seconds')
sources = {}


def read(path):
    data = path.read_bytes()
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


lock = read(R / 'test_lock.json')
protocol = read(R / 'protocol.json')
assert sha(protocol['backbone']) == protocol['backbone_sha'] == lock['backbone_sha']
lock_hash = sha(R / 'test_lock.json')


def te(e):
    return e['planner_telemetry']


def cell(e):
    return te(e)['opening_cell']


def action(e):
    return te(e)['actions_sha256']


def wins(rows):
    return sum(int(e['won']) for e in rows)


def paired(x, y):
    pos = sum(a['won'] > b['won'] for a, b in zip(x, y, strict=True))
    neg = sum(a['won'] < b['won'] for a, b in zip(x, y))
    n = pos + neg
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / (2 ** n))
    return dict(n=len(x), wins=wins(x), ref=wins(y), saved=pos, lost=neg, net=pos-neg,
                p_two_sided=round(p, 8), changed_actions=sum(action(a) != action(b) for a,b in zip(x,y)))


def load_group(panel, paths, blind=False):
    validate_panel(panel)
    rows = {}
    ref = None
    for name, path in paths.items():
        summary = read(path)
        if ref is None:
            ref = summary
        assert_paired(ref, summary)
        eps = summary['episodes']
        assert summary['n'] == len(eps) == len(panel['cases'])
        assert summary['panel_sha256'] == panel['sha256']
        if blind:
            assert summary['lock_sha256'] == lock_hash
        assert [int(e['won']) for e in eps] == summary['outcomes']
        assert summary['wins'] == wins(eps)
        for e, c in zip(eps, panel['cases']):
            assert e['case_id'] == c['case_id'] and e['seed'] == c['seed'] and action(e)
        if 'steps' in summary:
            assert sum(summary['steps'].values()) == sum(e['ep_len'] for e in eps)
        rows[name] = eps
    return rows


def budget(base, folder, tag, native):
    path = base / folder / tag
    rec = read(path / 'receipt.json')
    assert sha(rec.get('ckpt', rec.get('primary_ckpt'))) == rec.get('final_sha', rec.get('primary_sha'))
    files = list((base / native).glob('worker_*.steps'))
    assert len(files) == 16
    ledger = Counter()
    for f in files:
        for line in f.read_text().splitlines():
            category, status = line.split()
            assert status == 'ok'
            ledger[category] += 1
    assert ledger == Counter(rec['ledger'])
    assert sum(ledger.values()) == rec.get('total_steps', rec.get('total_native_steps'))
    bank = rec.get('bank_steps', 0)
    result = dict(total=sum(ledger.values()), bank=bank, prefix=ledger['pre_option']-bank,
                  window=ledger['skill_train'], combat=ledger['combat'])
    if folder == 'skills':
        audit = rec.get('audit', rec.get('audit_primary'))
        assert result['prefix'] == audit['pre_trigger_steps'] and result['combat'] == audit['post_handover_steps']
        d = path / 'primary' if 'primary_ckpt' in rec else path
        log = read(d / 'train_log.json')
        result.update(audit=audit, bank_summary=read(path/'bank_summary.json') if (path/'bank_summary.json').exists() else None,
                      active_samples=log['active_samples_total'], grad_updates=log['grad_updates'])
    return result


cost = {k: budget(root, folder, k, native) for root,folder,k,native in [
    (P,'skills','rally_team_dv','native_train_trt'),(P,'skills','rally_bb_raw','native_train_ctrl'),
    (R,'skills','r2_gap_new','native_train_r2_gap_new'),(R,'skills','r2_gap_old','native_train_r2_gap_old'),
    (R,'skills','r2_lowest_wr','native_train_r2_lowest_wr'),(R,'general',GEN,'native_gen_gen_eq_p3')]}
cost['main'] = {k: sum(cost[t][k] for t in ('rally_team_dv','r2_gap_new'))
                for k in ('total','bank','prefix','window','combat','active_samples','grad_updates')}


def rescale(panel, eps, workers=16):
    """Reconstruct original SMACv2 worker denominator and rebase it to each case."""
    def denom(i):
        team = panel['cases'][i]['reset_config']['team_gen']['enemy_team']
        return 200 + sum(10 + {'stalker':160, 'zealot':150, 'colossus':350}[u] for u in team)
    queue = [(0,i) for i in range(workers)]
    ret = []
    for i, e in enumerate(eps):
        t, w = heapq.heappop(queue)
        ret.append(e['ep_return'] * denom(w) / denom(i))
        heapq.heappush(queue, (t + e['ep_len'], w))
    return ret


def returns(panel, x, y):
    a, b = rescale(panel,x), rescale(panel,y)
    same = [i for i in range(len(x)) if action(x[i]) == action(y[i])]
    assert all(x[i]['won']==y[i]['won'] and x[i]['ep_len']==y[i]['ep_len'] for i in same)
    def stats(r,s):
        return dict(different=sum(abs(r[i]-s[i])>1e-5 for i in same),
                    max_diff=max(abs(r[i]-s[i]) for i in same),
                    loss_label_changed=sum(not x[i]['won'] and (r[i]>=12)!=(s[i]>=12) for i in same))
    return dict(same_actions=len(same), raw=stats([e['ep_return'] for e in x],[e['ep_return'] for e in y]),
                rebased=stats(a,b))


def pairtable(data, refs):
    return {k+' vs '+ref:paired(v,data[ref]) for ref in refs if ref in data for k,v in data.items() if k!=ref}


panels = {}
blind = {}
for key,checksum in lock['panels'].items():
    panel = panels[key] = validate_panel(read(R/'panels'/f'{key}.json'))
    assert checksum == panel['sha256'] == protocol['panels'][key]
    if key != 'r2_confirm_150':
        paths = {p.stem:p for p in sorted((R/'blind'/key).glob('*.json')) if p.stem in lock['plans']}
        blind[key] = load_group(panel, paths, True)

D = blind['blind_300']
B, F, G = (D[k] for k in (BB,FULL,GEN))
plans = lock['plans']
scope = plans[SCOPE]['scoped_cells']
assert plans[SCOPE]['gen_ckpt'] == plans[GEN]['backbone']
expected = [g if cell(f) in scope else b for b,f,g in zip(B,F,G)]
scope_match = None
if SCOPE in D:
    scope_match = paired(D[SCOPE],expected)
    assert scope_match['changed_actions']==scope_match['lost']==scope_match['saved']==0
triplets = Counter(''.join(str(int(e['won'])) for e in row) for row in zip(B,F,G))
upper = {k+' or '+r:sum(a['won'] or b['won'] for a,b in zip(D[k],D[r])) for k,r in [(BB,FULL),(FULL,GEN),(BB,GEN)]}


upper['all_three'] = sum(any(e['won'] for e in row) for row in zip(B,F,G))
gen_lost = [i for i,g in enumerate(G) if not g['won']]
conditional = paired([F[i] for i in gen_lost],[B[i] for i in gen_lost])


def strata(fn):
    out = {}
    for key in sorted(set(map(fn,F))):
        ids = [i for i,e in enumerate(F) if fn(e)==key]
        x,y,z = [[t[i] for i in ids] for t in (B,F,G)]
        out[key] = dict(full_base=paired(y,x),gen_full=paired(z,y),
                        gen_base=paired(z,x))
    return out


def fired(e):
    return ' -> '.join(te(e)['skills_triggered']) or 'none'


def diagnostic(rows):
    return dict(death_by_14=sum(e['diag']['first_death_step']<=14 and e['diag']['final_alive']<5 for e in rows),
                **{k:round(mean(e[field][k] for e in rows),5) for field,k in [
        ('diag','first_death_step'),('diag','final_alive'),('diag','multi_drop_steps'),
        ('bd','engage_spread'),('bd','focus_conc')]})


events = {}
for skill in {h['slot_id'] for e in F for h in te(e)['skill_events']}:
    rows = [(h,e) for e in F for h in te(e)['skill_events'] if h['slot_id']==skill]
    events[skill] = dict(n=len(rows), duration=sum(h['duration'] for h,e in rows),
        local_success=sum(h['local_success'] for h,e in rows), lost=sum(not e['won'] for h,e in rows),
        ally_death=sum(h['allies_lost_in_window']>0 for h,e in rows),
        support=sum(h['support_person_steps'] for h,e in rows),
        primary=sum(h['primary_agent_steps'] for h,e in rows),
        exits=Counter(h['exit_reason'] for h,e in rows))

dev = {}
dev_checks = {}
for phase in ('explore','confirm'):
    panel = read(P/f'panels/p0_dev_{phase}_150.json')
    prefix = phase+'1' if phase=='confirm' else phase
    paths = {p.stem.split('_150_',1)[1]:p for p in (P/'evals').glob(f'{phase}_150_*.json')}
    paths.update({p.stem.split('_150_',1)[1]:p for p in (R/'p1_evals').glob(f'{prefix}_150_*.json')})
    assert len(paths) == 9
    data = dev[phase] = load_group(panel,paths)
    dev_checks[phase] = dict(panel=panel['sha256'], wins={k:wins(v) for k,v in data.items()},
                             pairs=pairtable(data,['AB','RALLY_BB_RAW_AB','stat_context','BB']))
    if phase=='explore':
        exploration = panel
sel = read(R/'decisions/p1_selected.json')['selected_name']
ex = dev['explore']
compact = 'compact_balanced'
names = ['A','AB','BB','RALLY_TEAM_DV_AB']
gaps = {}
for group in ('old','new'):
    keys = names if group=='old' else names+[sel]
    common = [i for i in range(len(ex['A'])) if not any(ex[k][i]['won'] for k in keys)]
    sub = [i for i in common if cell(ex['A'][i]) == compact]
    anatomy = {}
    for k in ['A','AB',sel]:
        rows = ex[k]
        scaled = rescale(exploration,rows)
        anatomy[k] = dict(close_raw=sum(rows[i]['ep_return']>=12 for i in sub),
                          close_rebased=sum(scaled[i]>=12 for i in sub),
                          first_death=round(mean(rows[i]['diag']['first_death_step'] for i in sub),3),
                          spread=round(mean(rows[i]['bd']['engage_spread'] for i in sub),3))
    prompt = R/f'calls/d2_gap_{group}_tactic/attempt_00/prompt.txt'
    sources[str(prompt.relative_to(ROOT))] = sha(prompt)
    payload = json.loads(prompt.read_text().splitlines()[-1])['four_category_overlap']
    actual = payload['common_fail_anatomy_by_cell'][compact]
    assert sorted(payload['plans'])[0]=='A'
    assert len(common)==payload['counts']['common_fail'] and actual['count']==len(sub)
    assert actual['close_losses_ret12p']==anatomy['A']['close_raw']
    assert actual['mean_engage_spread']==anatomy['A']['spread']
    assert actual['mean_first_death_step']==anatomy['A']['first_death']
    gaps[group] = dict(n=len(common), compact_n=len(sub), compact_ids=[ex['A'][i]['case_id'] for i in sub],
        compact_same_A_llm=sum(action(ex['A'][i])==action(ex[sel][i]) for i in sub),
        anatomy=anatomy, sent=actual)
assert gaps['old']['compact_ids']==gaps['new']['compact_ids']
c2 = load_group(panels['r2_confirm_150'], {p.stem:p for p in (R/'confirm2_evals').glob('*.json')})
cross = read(R/'decisions/p3_cross_confirm2.json')
assert {k:wins(v) for k,v in c2.items()} == {k:v['wins'] for k,v in cross.items()}
def delta(row):
    return [int(a['won'])-int(b['won']) for a,b in zip(c2[row+'_plus_gap_new'],c2[row+'_plus_gap_old'])]
p3 = dict(wins={k:wins(v) for k,v in c2.items()},pairs=pairtable(c2,['old_none','new_none','old_plus_gap_old','new_plus_gap_old']),
          interaction=sum(delta('new'))-sum(delta('old')), same_switches=delta('new')==delta('old'))

row_breakdown = {}
for row in ['old','new']:
    row_breakdown[row] = {}
    for variant in ['none','plus_gap_new','plus_gap_old']:
        eps = c2[row+'_'+variant]
        row_breakdown[row][variant] = {c:wins([e for e in eps if cell(e)==c]) for c in sorted(set(map(cell,eps)))}
p3['by_cell'] = row_breakdown
p3['compact_n'] = sum(cell(e)==compact for e in c2['new_none'])
demands = read(R/'decisions/p2_demands.json')
for key,tag in [('gap_new','r2_gap_new'),('gap_old','r2_gap_old'),('lowest_wr','r2_lowest_wr')]:
    assert demands[key] == read(R/'skills'/tag/'receipt.json')['contract']
assert all(rule['support_mode']=='none' for rule in plans[FULL]['rules'])
assert all(te(e)['total_support_person_steps']==0 for e in F)
assert all(te(e)['opening_precall_features']['midline_margin_t0']<2 for e in F if cell(e)=='spread_balanced'
           and fired(e)=='none' and not te(e)['opening_precall_features']['enemy_visible_t0'])
general = read(R/'general'/GEN/'train_log.json')['meta']
assert general['init_ckpt']==protocol['backbone'] and general['env_steps_trained']==cost[GEN]['total']
for log in [P/'skills/rally_team_dv/train_log.json', R/'skills/r2_gap_new/primary/train_log.json']:
    assert read(log)['init_sha']==protocol['backbone_sha']

res = dict(as_of=now, test_lock=lock_hash, plan_count=len(plans), unique_plans=len({digest(v) for v in plans.values()}),
           fixed_ab_equals_old=plans['p1_fixed_ab']==plans['p3_gap_old_tactic'],
           blind={key:dict(wins={k:wins(v) for k,v in group.items()},pairs=pairtable(group,[BB,FULL,'p1_llm_context']))
                  for key,group in blind.items()},
           scope_match=scope_match, triplets_BFG=triplets,hindsight=upper, on_gen_losses_full_vs_base=conditional, budget=cost, events=events,
           full_steps=sum(e['ep_len'] for e in F), steps_with_skills=sum(v['duration'] for v in events.values()),
           by_cell=strata(cell), by_skills=strata(fired), by_trigger=strata(lambda e:'on' if te(e)['skills_triggered'] else 'off'),
           by_rare=strata(lambda e:'rare' if te(e)['opening_has_rare'] else 'normal'),
           by_scope=strata(lambda e:'in' if cell(e) in scope else 'out'),
           skipped_spread=Counter('visible' if te(e)['opening_precall_features']['enemy_visible_t0'] else 'other'
                                  for e in F if cell(e)=='spread_balanced' and fired(e)=='none'),
           compact_stats={k:diagnostic([e for e,f in zip(v,F) if cell(f)==compact]) for k,v in D.items()},
           returns={'full_base':returns(panels['blind_300'],F,B),'A_llm_explore':returns(exploration,ex['A'],ex[sel])},
           identity=read(P/'p0a_identity.json'), dev=dev_checks, selected=sel, gaps=gaps, p3=p3, sources=sources)

with (HERE/'blind_300.csv').open('w',newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['case_id','seed','opening_cell','skills','support_person_steps','rare_count','enemy_visible_t0',
        'midline_margin_t0',*D,'FULL_minus_BB','GEN_minus_FULL','actions_changed_vs_BB','FULL_early_death_14',
        'r2_local_success','r2_exit','r2_allies_lost','BB_first_death_or_end','FULL_first_death_or_end','GEN_first_death_or_end'])
    for i,(b,f,g) in enumerate(zip(B,F,G)):
        r2 = next((h for h in te(f)['skill_events'] if h['slot_id']=='r2_gap_new'),{})
        pre = te(f)['opening_precall_features']
        writer.writerow([f['case_id'],f['seed'],cell(f),fired(f),te(f)['total_support_person_steps'],pre['rare_count'],
            pre['enemy_visible_t0'],pre['midline_margin_t0'],*[int(v[i]['won']) for v in D.values()],
            int(f['won'])-int(b['won']),int(g['won'])-int(f['won']),int(action(f)!=action(b)),
            int(f['diag']['first_death_step']<=14 and f['diag']['final_alive']<5),r2.get('local_success'),
            r2.get('exit_reason'),r2.get('allies_lost_in_window'),*[e['diag']['first_death_step'] for e in (b,f,g)]])
(HERE/'audit.json').write_text(json.dumps(res,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')
print(now, {p:s['wins'] for p,s in res['blind'].items()})

