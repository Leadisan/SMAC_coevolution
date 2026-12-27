"""CPU readback of archived Protoss battles only. No runtime, models, or current experiment reads."""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import runpy

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
OLD = ROOT/'artifacts/protoss95_20261124/trials'
T = ROOT/'artifacts/protoss95_glm_20261125/trials'
FOUR = ROOT/'artifacts/curriculum_20261120/group'
A = {'old': 'giant_cover_switch', 'fm': 'forward_model', 'stop': 'hold_combat',
     's2': 's2_len64', 'G': 'k_kiteafter', 'F': 'mF', 'tweak': 'y_both',
     'base': 'm2_base', 'skip': 'm2_skip', 'noFM': 'm2_fmoff',
     'dodge': 'd5_free', 'keep': 'd5_keep'}
groups = [
    ('early', OLD, ['test1', 'test2', 'test3'], 'old fm'),
    ('dev', T, ['dev1','dev2','dev3'], 'old fm stop s2 G dodge keep'),
    ('mirror', T, ['refl1'], 'noFM base skip'),
    ('stop_test', T, [f'test{i}' for i in range(1,10)], 'fm stop'),
    ('sh1', T, ['sh1'], 's2 mA mD F G'),
    ('sh2', T, ['sh2'], 's2 F G'),
    ('nat', T, ['nat1'], 's2 F G tweak'),
    ('final', T, ['test10','test11','test12'], 's2 G'),
]
arm_hash={}
sources={}

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def result(root, panel, arm, i, seed, manifest, identity):
    name=A.get(arm,arm)
    if name not in arm_hash:
        path=root/f'arms/{name}.json'
        arm_hash[name]=sha(path)
        assert sha(T/f'arms/{name}.json') == arm_hash[name]
        for k,h in read(path)['sources'].items():
            if k not in sources: sources[k]=sha(ROOT/k)
            assert h==sources[k], k
    path=root/f'games/{panel}/{name}/{i:03d}'
    ok=read(path/'complete.json')
    file=path/str(ok['attempt'])/'result.json'
    res=read(file)
    assert ok['result']==sha(file) and res['arm_sha']==arm_hash[name] and res['manifest_sha']==manifest, file
    ep=res['episode']
    assert ep['sc2_seed']==seed and ep['complete'] and ep['scenario_sha256']==identity, file
    assert ep['balance_audit']['passed'] and ep['balance_audit']['mode']=='native'
    return ep['initial_state_sha256'],int(ep['outcome']=='win'),file,res

def trace(item):
    path=item[2].with_name('trace.jsonl.gz')
    assert sha(path)==item[3]['trace_sha']
    with gzip.open(path) as f:
        xs=list(map(json.loads,f))
    assert len(xs)==item[3]['episode']['steps'] and xs[-1]['done']
    return xs

def pair(c,r,n):
    c.update(n=1,ref=r,wins=n,saved=int(n>r),lost=int(n<r),net=n-r)

def exact(c):
    s,l=c['saved'],c['lost']
    return min(1,2*sum(math.comb(s+l,i) for i in range(min(s,l)+1))/(2**(s+l)))

def allied_ratio(u):
    life,shield={4:(200,150),73:(100,50),74:(80,80)}[u[0]]
    return (u[2]/life+u[3]/shield)/2

def analyze_nat(start,i,r,w,wide,typ,tally,samples,grp,tree):
    xs=trace(r['G'])
    ys=trace(r['F'])
    assert all(t['step']==j+1 for j,t in enumerate(xs))
    c=tally['all']
    fm=hold=False
    for j,t in enumerate(xs):
        held=t['tactic']['support']['held']
        ev=t['tactic']['events']
        fm |= bool(ev)
        hold |= bool(held)
        c.update(fm_frames=bool(ev),fm_orders=len(ev),held_orders=len(held))
        for u in held:
            assert t['actions'][int(u[1:])]==1 and t['allies'][u][4]<=4
            assert not any(t['masks'][int(u[1:])][6:])
            if j+1<len(xs) and u in xs[j+1]['allies']:
                c['held_observed']+=1
                c['held_cd_jump']+=int(xs[j+1]['allies'][u][4]>t['allies'][u][4])
        for u,(old,new) in ev.items():
            assert new==t['actions'][int(u[1:])] or u in held
            c['fm_held_same_slot'] += u in held
            c['fm_intact'] += new==t['actions'][int(u[1:])]
    c.update(fm_games=fm,held_games=hold)
    first=None
    for j,(x,y) in enumerate(zip(xs,ys)):
        c['prefix_checks']+=1
        aligned=all(x[k]==y[k] for k in ['allies','visible_enemies','masks','before'])
        assert aligned, (i,j)
        c['prefix_mismatch']+=int(not aligned)
        assert x['tactic']['phase']==y['tactic']['phase']
        if x['actions']!=y['actions']:
            first=(j,x,y)
            break
    if not first:
        assert len(xs)==len(ys) and w['G']==w['F']
        c['same_commands']+=1
    else:
        j,x,y=first
        assert wide and x['tactic']['phase']=='combat'
        c['diff_commands']+=1
        changed=[(n,aa,bb) for n,(aa,bb) in enumerate(zip(x['actions'],y['actions'])) if aa!=bb]
        cool=[(n,aa,bb) for n,aa,bb in changed if 2<=aa<=5 and bb>=6 and x['allies']['u'+str(n)][4]>11]
        pair(tally['first_attack_to_move_above11' if cool else 'other_first_change'],w['F'],w['G'])
        if cool:
            # Necessary conditions only, evaluated on old traces, never routed as an actual V14 game.
            healthy=all(allied_ratio(x['allies']['u'+str(n)])>.6 for n,_,_ in cool)
            overlaps=[]
            for n,aa,bb in cool:
                u=x['allies']['u'+str(n)]
                same=any(any(p and q for p,q in zip(x['masks'][n][6:],x['masks'][m][6:]))
                         for m in range(5) if m!=n)
                if u[0]==74 and allied_ratio(u)<=.6 and len(x['allies'])>=3 and same:
                    overlaps.append(n)
            pair(tally['all_movers_healthy' if healthy else 'nonhealthy_mover'],w['F'],w['G'])
            pair(tally['partial_s7400_match' if overlaps else 'fails_s7400_checks'],w['F'],w['G'])
            n,aa,bb=cool[0]
            key='u'+str(n)
            ally=x['allies'][key]
            cover=[m for m,act in enumerate(x['actions']) if act==bb and y['actions'][m]==bb]
            if len(changed)==1 and not x['tactic']['events'] and not y['tactic']['events'] and cover and ally[0]==74:
                outcome='save' if w['F']<w['G'] else 'loss' if w['F']>w['G'] else ''
                if outcome and typ=='3s2z':
                    samples.setdefault('3s2z_'+outcome,dict(index=i,seed=start['sc2_seed'],outcomes=w,step=x['step'],
                        mover=key,cover=cover,old=y['actions'],new=x['actions'],allies=x['allies'],
                        foes=x['visible_enemies'],masks=x['masks'],sha=x['before'],same_prefix=aligned,
                        nextG=xs[j+1]['allies'].get(key) if len(xs)>j+1 else None,
                        nextF=ys[j+1]['allies'].get(key) if len(ys)>j+1 else None))
    # Approximate four-unit tree replay from rounded public recordings. Do not infer causal credit.
    option=grp['GroupSkill'](4,tree)
    for t in xs:
        option.act_row(t,t['actions'])
        if option.ended:break
    b=option.binding
    if first:
        other=grp['GroupSkill'](4,tree)
        for t0 in ys:
            other.act_row(t0,t0['actions'])
            if other.ended:break
        prev=other.binding
        at=first[0]+1
        if prev and b and min(prev['step'],b['step'])>at:
            key='downstream'
            pair(tally[key],w['F'],w['G'])
            if prev['front']!=b['front'] or prev['cover']!=b['cover'] or prev['primary']!=b['primary']:
                pair(tally[key+'_new_roles_or_target'],w['F'],w['G'])
            if option.arm!=other.arm:
                pair(tally[key+'_new_tree_choice'],w['F'],w['G'])
            if (b['front'],b['cover'],b['primary'])==(prev['cover'],prev['front'],prev['primary']):
                pair(tally[key+'_same_target_swap'],w['F'],w['G'])
        if i==346:
            assert at==19 and prev['step']==b['step']==21
            samples['346_compare']={name:dict(binding=agent.binding,arm=agent.arm,
                frames=[{k:t0[k] for k in ('step','actions','allies','before','tactic')}
                        for t0 in seq[18:22]]) for name,agent,seq in [('F',other,ys),('G',option,xs)]}
    if not b or option.arm!='relay':return
    e=next((e for e in option.events if e['mover']),None)
    if not e:return
    j=e['step']-1
    t=xs[j]
    mk,ck=b['front'],b['cover']
    mover,cover,enemy=map(grp['index'], [mk,ck,b['primary']])
    u=t['allies'][mk]
    if t['actions'][mover]!=e['orders'][mover] or t['actions'][cover]!=6+enemy:return
    c=tally['first_tree_motion_matches_final_pair']
    c['games']+=1
    c['stalker']+=u[0]==74
    c['stalker_vit_le_06']+=u[0]==74 and allied_ratio(u)<=.6
    shared=any(any(x and y for x,y in zip(t['masks'][mover][6:],t['masks'][k][6:])) for k in range(5) if k!=mover)
    c['stalker_vit_le_06_shared']+=u[0]==74 and allied_ratio(u)<=.6 and shared
    if (typ=='3s2z' and u[0]==74 and t['allies'][ck][0]==74 and allied_ratio(u)>.6 and
        t['allies'][ck][4]<=8 and not t['tactic']['events'] and shared and t['step']==b['step']):
        samples.setdefault('tree',dict(index=i,seed=start['sc2_seed'],outcomes=w,binding=b,event=e,
            actions=t['actions'],masks=t['masks'],allies=t['allies'],foes=t['visible_enemies'],
            held=t['tactic']['support']['held'],visible_threats=grp['threats'](t,mk),
            next_actors=xs[j+1]['allies'] if j+1<len(xs) else {}))

def main():
    data={}
    samples={}
    tally=defaultdict(Counter)
    seen=set()
    tree=read(FOUR/'tree_4.json')['tree']
    grp=runpy.run_path(str(FOUR/'group_policy.py'))
    for group,root,panels,names in groups:
        arms=names.split()
        rows=defaultdict(Counter)
        for panel in panels:
            f=root/f'manifests/{panel}.json'
            manifest=sha(f)
            config=read(f)
            assert config['env_args']['unit_balance']=='native'
            print(group,panel,len(config['episodes']),flush=True)
            for i,start in enumerate(config['episodes'],1):
                seed=start['sc2_seed']
                assert seed not in seen
                seen.add(seed)
                r={a:result(root,panel,a,i,seed,manifest,start['sha256']) for a in arms}
                assert len({v[0] for v in r.values()})==1
                w={a:v[1] for a,v in r.items()}
                setup=start['episode_config']
                xy=setup['ally_start_positions']['item']
                wide=max(math.dist(x,y) for x in xy for y in xy)>6
                team=setup['team_gen']['ally_team']
                typ=''.join(str(team.count(v))+v[0] for v in ('stalker','zealot','colossus') if v in team)
                if group=='nat':analyze_nat(start,i,r,w,wide,typ,tally,samples,grp,tree)
                for j,a in enumerate(arms):
                    for b in arms[j+1:]:
                        for sub in ['all','wide' if wide else 'tight']+(['wide_'+typ] if group=='nat' and wide else []):
                            pair(rows[f'{sub} {a} {b}'],w[a],w[b])
        data[group]={k:dict(c,p=exact(c)) for k,c in rows.items()}
    assert tally['all']['prefix_mismatch']==0
    report=dict(groups=data,tally=tally,samples=samples,arm_sha256=arm_hash,verified_sources=len(sources),seeds=len(seen))
    (OUT/'counts.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':main()
