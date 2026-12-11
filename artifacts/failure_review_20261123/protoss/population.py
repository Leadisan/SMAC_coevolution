"""Account for all frozen Protoss baselines with native deaths, public traces and paired outcomes."""
import math, hashlib, os
from collections import Counter
from itertools import combinations
from pathlib import Path
import mpyq
from s2protocol import versions
from diagnostic_cases import HERE, ARCH, read, save, load, get_rows, gap, first_lost
DEC=versions.build(75689)
TYPES={'Zealot','Colossus','Stalker'}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def tracker(p):
    born={};events=[]
    arc=mpyq.MPQArchive(str(p))
    for z in DEC.decode_replay_tracker_events(arc.read_file('replay.tracker.events')):
        key=z.get('m_unitTagIndex'),z.get('m_unitTagRecycle')
        kind=z['_event'];name=z.get('m_unitTypeName',b'').decode()
        if kind.endswith('UnitBornEvent') and name in TYPES:
            born[key]=(z['m_controlPlayerId'],name)
        if kind.endswith('UnitDiedEvent') and key in born:
            owner,name=born[key];loop=z['_gameloop']
            events.append(dict(owner=owner,kind=name,loop=loop,step=max(1,math.ceil((loop-2)/8))))
    assert Counter(a for a,b in born.values())=={1:5,2:5}
    return events
def record(row):
    p=ARCH/row['result_path'];ref=read(p);assert ref['trace_sha']==sha(p.with_name('trace.jsonl.gz')) and ref['archive']['replay_sha256']==sha(p.with_name('episode.SC2Replay'))
    comp=read(p.parents[1]/'complete.json'); assert comp.get('result',comp.get('sha'))==sha(p)
    ep=ref['episode'];assert ep['complete'] and ep['outcome']==row['outcome']
    t=load(row);events=tracker(p.with_name('episode.SC2Replay'))
    info=ep['info'];aa=[v for v in events if v['owner']==1];ee=[v for v in events if v['owner']==2]
    assert info['dead_allies']==len(aa) and info['dead_enemies']==len(ee), (row['seed'],info,events)
    afirst=aa[0]['loop'] if aa else math.inf;efirst=ee[0]['loop'] if ee else math.inf
    red=['own','enemy','tie'][(1 if afirst>efirst else 2 if afirst==efirst else 0)]
    code=dict(first=red,first_ally=aa[0] if aa else None,first_enemy=ee[0] if ee else None, two_allies_before_enemy=len(aa)>1 and aa[1]['loop']<efirst,
              two_enemies_before_ally=len(ee)>1 and ee[1]['loop']<afirst,
              ally_deaths=len(aa),enemy_deaths=len(ee),events=events)
    idx,casualties=first_lost(t)
    if casualties:
        rr=t[idx];item=casualties[0];ub=rr['allies'];v=ub[item];fo=rr['visible_enemies']
        threats=[e for e,s in fo.items() if gap(s,v)<=.05]; helpers=[];firing=[]
        for h,w in ub.items():
            if h==item or w[4]>8:continue
            i=int(h[1:])
            reachable=[e for e in threats if gap(w,fo[e])<=.05 and rr['masks'][i][6+int(e[1:])]]
            if reachable:
                helpers.append(h)
                if rr['actions'][i]>=6 and 'e'+str(rr['actions'][i]-6) in reachable:firing.append(h)
        code['first_ally_context']=dict(pre_step=rr['step'],ids=casualties,subject=item,type=v[0],hp=v[2]+v[3],threats=threats,helpers=helpers,on_threat=firing,
            command=rr['actions'][int(item[1:])],other_allies=len(ub)-1)
    else:code['first_ally_context']=None
    # Use decision-one geometry. Exposure counts use public visible positions, independent of SC2 enemy orders.
    start=t[0];team=list(start['allies'].values());visible=start['visible_enemies']
    code['initial_roster']=[u[0] for u in team]
    code['initial_diameter']=max(math.dist(a[1],b[1]) for a,b in combinations(team,2))
    code['isolated_initial']=max(min(math.dist(u[1],v[1]) for v in team if v is not u) for u in team)
    code['initial_visible']=len(visible)
    return code
def links(row):
    f=(ARCH/row['result_path']).parent
    return ' · '.join('['+name+']('+os.path.relpath(f/file,HERE)+')' for file,name in [('trace.jsonl.gz','逐拍'),('episode.SC2Replay','回放')])
def write_index(rows,all_data):
    pre=['# 神族失败对局逐局索引','','每行是一组相同开局。逐拍文件记录每拍提交前的可见单位和冷却、五个原生命令、合法掩码及状态哈希，回放可在游戏中观看。首亡来自原生回放。平局计入胜率分母。','']
    for title,selected in [('原部署的 62 局失败和 1 局平局',[s for s,arms in rows.items() if arms['baseline']['outcome']!='win']),('探索候选新增的 13 局败局',[s for s,arms in rows.items() if arms['baseline']['outcome']=='win' and arms['both']['outcome']=='loss'])]:
        pre+=['## '+title,'','| 开局 | 原部署 | 新技能＋决策树 | 原部署首亡 | 原部署逐拍与回放 | 候选逐拍与回放 |','| --- | --- | --- | --- | --- | --- |']
        for seed in sorted(selected):
            ar=rows[seed];b=ar['baseline'];c=ar['both'];q=all_data[seed]
            tag={'win':'胜','loss':'负','draw':'平'}
            det={'own':'我','enemy':'敌','tie':'同拍内同循环'}[q['first']]
            first=min((v['step'] for v in q['events']),default='无')
            pre.append(f"| {seed} | {tag[b['outcome']]} | {tag[c['outcome']]} | {det}，第{first}拍 | {links(b)} | {links(c)} |")
        pre.append('')
    (HERE/'神族败局轨迹索引.md').write_text('\n'.join(pre)+'\n')
def last_duels(rows, group):
    duels=[]
    for seed,r in group.items():
        allies=enemies=5
        for loop in sorted({v['loop'] for v in r['events']}):
            casualties=[v['owner'] for v in r['events'] if v['loop']==loop]
            allies-=casualties.count(1);enemies-=casualties.count(2)
            if (allies,enemies)!=(1,1):
                continue
            after=1+math.ceil((loop-2)/8)
            t=load(rows[seed]['baseline'])
            state=next((v for v in t if v['step']>=after and len(v['allies'])==len(v['visible_enemies'])==1),None)
            duel=dict(seed=seed,outcome=r['outcome'],entry_loop=loop,visible=bool(state))
            if state:
                (aid,u),=state['allies'].items();(eid,v),=state['visible_enemies'].items()
                own_index=int(aid[1:]);attack=6+int(eid[1:])
                duel.update(step=state['step'],unit=aid,enemy=eid,types=[u[0],v[0]],
                            hp=[u[2]+u[3],v[2]+v[3]],command=state['actions'][own_index],
                            shootable=bool(state['masks'][own_index][attack]))
            duels.append(duel)
            break
    save(HERE/'last_duels.json',duels)
def run():
    rows=get_rows();group={}; tally=Counter()
    for seed,ar in sorted(rows.items()):
        b=ar['baseline'];c=ar['both']
        assert b['initial']==c['initial'] and b['scenario']==c['scenario']
        rec=record(b);group[seed]=dict(seed=seed,split=b['split'],outcome=b['outcome'],combined=c['outcome'],**rec)
        tally[b['outcome'],c['outcome']]+=1
    save(HERE/'population.json',list(group.values()))
    last_duels(rows,group)
    write_index(rows,group)
    print(tally)
    for out in ('win','loss','draw'):
        s=[r for r in group.values() if r['outcome']==out];cc=[r['first_ally_context'] for r in s if r['first_ally_context']]
        print(out,len(s),Counter(r['first'] for r in s),sum(r['two_allies_before_enemy'] for r in s),sum(r['two_enemies_before_ally'] for r in s),len(cc))
        print(Counter((min(len(c['threats']),2),min(len(c['helpers']),1)) for c in cc))
        print('friend first counts',Counter((len(c['threats'])>=2,len(c['helpers'])==0) for r in s if r['first']=='own' and (c:=r['first_ally_context'])))
        print('unreturned shots after 1st friendly',Counter(r['enemy_deaths'] for r in s))
if __name__=='__main__':run()
