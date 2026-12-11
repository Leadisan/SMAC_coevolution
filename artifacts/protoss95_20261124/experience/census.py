"""Audit every pre-campaign, native, source-locked incumbent in the artifact tree."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from itertools import combinations
from math import dist,ceil,inf
import gzip
import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=ROOT/'artifacts'
sys.path.insert(0,str(ART/'failure_review_20261123/protoss'))
from population import tracker
from diagnostic_cases import gap
FROZEN='1842352ca2b35e675294cf60ccd928a4f22a3ad92f5dab87c69be9af316db825'
KIND={4:'巨像',73:'狂热者',74:'追猎者'}

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,obj): (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
def relative(p):return str(p.relative_to(ROOT))
def role(p):
    if 'cycle_20261122' in p.parts and p.parts[-5] in ('dev','learn','check','fresh'):return 'development'
    return 'retrospective'
def find_runs():
    paths=subprocess.check_output(['rg','-l','--hidden','--no-ignore','-g','result.json','-g','!protoss95_20261124/**','"arm_sha"\\s*:\\s*"'+FROZEN+'"',str(ART)])
    files=[Path(p) for p in paths.decode().splitlines() if 'protoss95_20261124' not in Path(p).parts]
    named=subprocess.check_output(['rg','--files','--hidden','--no-ignore',str(ART),'-g','result.json'])
    named=[Path(p) for p in named.decode().splitlines() if 'giant_cover_switch' in Path(p).parts and 'protoss95_20261124' not in Path(p).parts]
    assert set(named)<=set(files),(len(named),set(named)-set(files))
    groups=defaultdict(list);panels=Counter()
    for p in sorted(files):
        run=read(p);ep=run['episode'];assert run['arm_sha']==FROZEN and ep['complete'] and run['archive']['game_version']=='4.10.0.75689'
        assert ep['balance_audit']['passed'] and ep['balance_audit']['mode']=='native'
        completion=p.parents[1]/'completion.json'
        if not completion.exists():completion=p.parents[1]/'complete.json'
        if completion.exists():
            stamp=read(completion);assert sha(p) in stamp.values()
        else:
            assert 'parity' in p.parts or 'warm_check' in p.parts,(p,completion)
        tr=p.with_name('trace.jsonl.gz');replay=p.with_name('episode.SC2Replay')
        assert sha(tr)==run['trace_sha'] and sha(replay)==run['archive']['replay_sha256']==ep['replay_sha256']
        key=(ep['sc2_seed'],ep['scenario_sha256'],ep['initial_state_sha256'])
        groups[key].append(p)
        panels[str(p.relative_to(ART)).split('/games/')[0].split('/parity/')[0].split('/warm_check/')[0]+'/'+run['split']]+=1
    rows=[]
    for (seed,scenario,initial),files_ in sorted(groups.items()):
        primary=min(files_,key=lambda p:(p.parts[-4]!='giant_cover_switch','failure_review' in relative(p),relative(p)))
        if len(files_)>1:
            raw={hashlib.sha256(gzip.decompress(p.with_name('trace.jsonl.gz').read_bytes())).hexdigest() for p in files_}
            outcome={read(p)['episode']['outcome'] for p in files_}
            assert len(raw)==len(outcome)==1
        rows.append(dict(seed=seed,scenario=scenario,initial=initial,role=role(primary),split=primary.parts[-5],
                         path=relative(primary),copies=[relative(p) for p in files_ if p!=primary]))
    assert len({r['seed'] for r in rows})==len(rows)
    return rows,dict(sorted(panels.items())),len(files)
def enemyhp(u):return round(u[2]+u[3],3)
def first_window(t,death):
    if not death:return None
    # Frame i starts at SC2 loop 2+8*i. Death falling on the end boundary belongs to this action.
    i=max(0,ceil((death['loop']-2)/8)-1)
    if i>=len(t)-1:return None
    f=t[i];current=f['allies'];after=t[i+1]['allies']
    dead=[k for k in current if k not in after]
    if not dead:return None
    actors={}
    for a in dead:
        u=current[a];threats=[e for e,v in f['visible_enemies'].items() if gap(v,u)<=.05]
        cover=[]
        for b,w in current.items():
            if a==b or w[4]>8:continue
            can=[e for e in threats if gap(w,f['visible_enemies'][e])<=.05 and f['masks'][int(b[1:])][6+int(e[1:])]]
            if can:cover.append([b,can])
        actors[a]=dict(kind=u[0],hp=enemyhp(u),cooldown=u[4],action=f['actions'][int(a[1:])],visible_threats=threats,ready_support=cover)
    return dict(step=f['step'],actors=actors,allied_orders=f['actions'],visible=list(f['visible_enemies']))
def analyze(row):
    p=ROOT/row['path'];run=read(p);ep=run['episode']
    with gzip.open(p.with_name('trace.jsonl.gz'),'rt') as f:t=[json.loads(l) for l in f]
    d=tracker(p.with_name('episode.SC2Replay'));ordered=defaultdict(list)
    for v in d:ordered[v['loop']].append(v)
    team=t[0]['allies']; diam=max(dist(v[1],w[1]) for v,w in combinations(team.values(),2))
    own=enemy=5;early_own=[];early_enemy=[];lead=False;lead2=False;duel=None
    for loop,ev in sorted(ordered.items()):
        for v in ev:(early_own if v['owner']==1 else early_enemy).append(v)
        own-=sum(v['owner']==1 for v in ev);enemy-=sum(v['owner']==2 for v in ev)
        if own and enemy:
            lead|=own>enemy;lead2|=own>=enemy+2
        if duel is None and own==enemy==1:
            st=1+ceil((loop-2)/8);duel=dict(loop=loop)
            entry=next((x for x in t if x['step']>=st and len(x['allies'])==len(x['visible_enemies'])==1),None)
            if entry:
                (a,v),=entry['allies'].items();(e,w),=entry['visible_enemies'].items()
                duel.update(step=entry['step'],actor=a,target=e,kinds=[v[0],w[0]],hp=[enemyhp(v),enemyhp(w)],own_action=entry['actions'][int(a[1:])])
    assert len(early_own)==ep['info']['dead_allies'] and len(early_enemy)==ep['info']['dead_enemies']
    aw=early_own[0]['loop'] if early_own else inf;ew=early_enemy[0]['loop'] if early_enemy else inf
    row.update(outcome=ep['outcome'],steps=len(t),roster=sorted(v[0] for v in team.values()),diameter=round(diam,3),initial_visible=len(t[0]['visible_enemies']),
        first=('own' if aw<ew else 'enemy' if ew<aw else 'both'),own_first_step=early_own[0]['step'] if early_own else None,
        enemy_first_step=early_enemy[0]['step'] if early_enemy else None,own_losses=len(early_own),enemy_losses=len(early_enemy),
        early_double_loss=len(early_own)>1 and early_own[1]['loop']<ew,early_double_kill=len(early_enemy)>1 and early_enemy[1]['loop']<aw,
        had_lead=lead,had_two_lead=lead2,first_ally_window=first_window(t,early_own[0] if early_own else None),
        penultimate_window=first_window(t,early_own[3] if len(early_own)>3 else None),late_duel=duel)
    return row

def tally(rows):
    d={}
    for name in ('win','loss','draw','timeout'):
        g=[r for r in rows if r['outcome']==name]
        if not g:continue
        windows=[r['first_ally_window'] for r in g if r['first_ally_window']]
        duel=[r['late_duel'] for r in g if r['late_duel']]
        view=[r for r in duel if 'hp' in r]
        d[name]=dict(openings=len(g),first=dict(Counter(r['first'] for r in g)),enemy_deaths=dict(Counter(r['enemy_losses'] for r in g)),
            two_down_before_return=sum(r['early_double_loss'] for r in g),two_foes_before_loss=sum(r['early_double_kill'] for r in g),
            held_ground_lead=sum(r['had_lead'] for r in g),held_two_ground_lead=sum(r['had_two_lead'] for r in g),
            first_window=len(windows),no_cover_on_multiple_visible_threats=sum(any(len(x['visible_threats'])>=2 and not x['ready_support'] for x in w['actors'].values()) for w in windows),
            duel=len(duel),duel_visible=len(view),duel_hp_behind=sum(r['hp'][0]<r['hp'][1] for r in view),duel_hp_gap_median=median(r['hp'][0]-r['hp'][1] for r in view) if view else None)
    return d
def cat(r):
    x=[]
    if r['early_double_loss']:x.append('先折两人')
    if r['late_duel'] is not None and 'hp' in r['late_duel'] and r['late_duel']['hp'][0]<r['late_duel']['hp'][1]:x.append('低血盾进单挑')
    if r['had_lead']:x.append('曾有人数优势')
    if r['first_ally_window'] and any(len(a['visible_threats'])>=2 and not a['ready_support'] for a in r['first_ally_window']['actors'].values()):x.append('首损时多敌覆盖且缺援')
    return x
def location(x):
    return Path(os.path.relpath((ROOT/x['path']).parent,HERE)).as_posix()
def nearby(r,wins):
    # Only compare to wins from the same data role. An exact type-and-layout match is preferred.
    def dist_key(w):
        same_shape=(r['diameter']>6)==(w['diameter']>6)
        same_comp=r['roster']==w['roster']
        return (not same_comp,not same_shape,abs(r['initial_visible']-w['initial_visible']),abs(r['diameter']-w['diameter']),w['seed'])
    return min(wins,key=dist_key)

def index(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['outcome']=='win':groups[r['role']].append(r)
    lines=['# 神族现任冻结部署败局及同类胜局','','每行的失败与参照胜局来自同一资料分区。优先匹配相同五人阵容、出生集中或分散、初始可见敌人数和初始直径。参照胜局是相似局面，不能用于单拍因果归因。首损窗口列出受压者、公开可见范围覆盖它的敌人，以及能在下一个八循环内合法还击这些敌人的队友。数字表示决策步，队员 u、敌人 e。','']
    for group in ('development','retrospective'):
        losses=[r for r in rows if r['role']==group and r['outcome']=='loss']
        lines.extend(['## '+{'development':'历史开发败局','retrospective':'历史留出、试点及正式败局'}[group]+f'（{len(losses)}）','','| 失败种子 | 阵容和队形 | 我／敌首损步 | 首损受压者；威胁／可支援人数 | 敌阵亡 | 观察到的现象 | 对局与同类胜局 |','|---|---|---|---|---:|---|---|'])
        for r in losses:
            w=nearby(r,groups[group]);r['matched_win']=w['seed'];a=r['first_ally_window']
            window='、'.join(f"{k}（{len(v['visible_threats'])}/{len(v['ready_support'])}）" for k,v in a['actors'].items()) if a else '终局边界或无可定位帧'
            roster=' '.join(f'{n}{KIND[t]}' for t,n in Counter(r['roster']).items())
            rp,wp=location(r),location(w); same=r['roster']==w['roster'] and (r['diameter']>6)==(w['diameter']>6)
            lines.append(f"| {r['seed']} | {roster}，{'分散' if r['diameter']>6 else '集中'} | {r['own_first_step'] or '无'}／{r['enemy_first_step'] or '无'} | {window} | {r['enemy_losses']} | {'、'.join(cat(r)) or '其他'} | [逐拍]({rp}/trace.jsonl.gz) · [回放]({rp}/episode.SC2Replay) · [对照胜 {w['seed']}]({wp}/trace.jsonl.gz){'' if same else '（近似匹配）'} |")
        lines.append('')
    (HERE/'全部败局与胜局对照.md').write_text('\n'.join(lines)+'\n')
def main():
    rows,panels,n=find_runs()
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(analyze,rows,chunksize=10))
    index(rows);dump('all_openings.json',rows)
    dep=[r for r in rows if r['role']=='development']
    devs={r['seed'] for r in dep};historical={r['seed'] for r in rows if r['role']=='retrospective'};assert not devs&historical
    result=dict(source_hash=FROZEN,archives=n,unique=len(rows),distinct_native_initials=len({r['initial'] for r in rows}),panels=panels,
        all=tally(rows),development=tally(dep),retrospective=tally([r for r in rows if r['role']=='retrospective']))
    dump('census_summary.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
