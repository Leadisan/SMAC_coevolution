"""Freeze then test the GLM region policy on 64 new public-roster-selected Protoss layouts."""
import gzip, hashlib, json, math, random, sys
from pathlib import Path
import develop as dev
from bridge.scenarios import generate_manifest,validate_manifest
from bridge.config import digest
HERE=Path(__file__).resolve().parent
D=HERE/'development'
ARMS=['giant_cover_switch','guarded_model','impact_delay','region_guard']
NAME='confirm_contact64'
SOURCES=[(296810000,22),(296812000,21),(296814000,21)]
def geometry(e):
    c=e['episode_config'];t=c['team_gen']
    return json.dumps([t['ally_team'],t['enemy_team'],c['ally_start_positions']['item'],c['enemy_start_positions']['item']],sort_keys=True)
def qualifies(e):
    c=e['episode_config'];pts=c['ally_start_positions']['item']
    return c['team_gen']['ally_team'].count('stalker')>=4 and max(math.dist(a,b) for a in pts for b in pts)>12.
def write_once(p,obj):
    if p.is_file():assert json.loads(p.read_text())==obj,p
    else:dev.n.write(p,obj)
def init():
    dev.setup(ARMS)
    write_once(dev.n.arm_path(dev.BASE),dev.n.read(dev.OLD/'arms'/f'{dev.BASE}.json'))
    seen=set();layouts=set();cfg=dev.n.read(dev.n.manifest('train1'))['env_args']
    for folder in [HERE.parent/'trials/manifests',dev.OLD/'manifests',dev.CYCLE/'manifests',dev.ROOT/'artifacts/races_20261121/protoss/manifests']:
        for manifest in folder.glob('*.json'):
            for e in dev.n.read(manifest)['episodes']:
                seen.add(e['sc2_seed']);layouts.add(geometry(e))
    chosen=[];details=[]
    for start,n in SOURCES:
        m=generate_manifest(cfg,1200,start);validate_manifest(m)
        accepted=[e for e in m['episodes'] if qualifies(e)][:n]
        assert len(accepted)==n
        for e in accepted:
            assert e['sc2_seed'] not in seen and geometry(e) not in layouts
            seen.add(e['sc2_seed']);layouts.add(geometry(e));chosen.append(dict(e,index=len(chosen)))
        details.append(dict(seed=start,target=n,draw=1200,source_manifest=m['sha256'],accepted=[e['sc2_seed'] for e in accepted]))
    body=dict(version=1,seed=SOURCES[0][0],env_args=cfg,episodes=chosen);target=dict(body,sha256=digest(body));validate_manifest(target)
    write_once(dev.n.manifest(NAME),target)
    lock={'map':'10gen_protoss','mode':'fresh conditional confirmation only','declared_selection':'first eligible layouts per generator / at least 4 Stalkers and native spawn diameter above 12 / outcomes unopened','number':len(chosen),'prior_dev_overlap':0,'panel':target['sha256'],'sources':details,'arms':{a:dev.n.sha(dev.n.arm_path(a)) for a in ARMS},'primary':'region_guard vs guarded_model','same_model_ablation':'region_guard vs impact_delay','other_comparison':'giant_cover_switch','statistic':'within-seed paired wins, two-sided exact sign p for discordances, interval from 20000 whole-opening paired bootstrap draws with seed 7503','updates_prohibited':True}
    write_once(D/'contact64_protocol.json',lock)
def paired(rows,a,b):
    n=len(rows);w0=sum(r[a]=='win' for r in rows);w1=sum(r[b]=='win' for r in rows);d=[int(r[b]=='win')-int(r[a]=='win') for r in rows]
    s,l=d.count(1),d.count(-1)
    pv=min(1.,2*sum(math.comb(s+l,j) for j in range(min(s,l)+1))/2**(s+l))
    rng=random.Random(7503)
    if n:
        boot=sorted(sum(rng.choices(d,k=n))/n for _ in range(20000))
        ci=[round(boot[500],4),round(boot[19499],4)]
    else:ci=None
    return dict(n=n,baseline_wins=w0,candidate_wins=w1,saved=s,lost=l,difference=(w1-w0)/n if n else None,bootstrap95=ci,paired_p=pv)
def report():
    rows=[]
    for i in range(1,65):
        paths={a:dev.n.home(NAME,a,i) for a in ARMS}
        if not all((p/'complete.json').is_file() for p in paths.values()):continue
        attempts={a:p/str(dev.n.read(p/'complete.json')['attempt']) for a,p in paths.items()}
        rs={a:dev.n.read(p/'result.json')['episode'] for a,p in attempts.items()}
        assert len({v['initial_state_sha256'] for v in rs.values()})==1
        assert len({v['scenario_sha256'] for v in rs.values()})==1
        with gzip.open(attempts['region_guard']/'trace.jsonl.gz','rt') as f:first=json.loads(next(f))
        us=first['allies'].values();diam=max(math.dist(a[1],b[1]) for a in us for b in us)
        deployed=first['tactic']['opening_option'];assert deployed==('glm_contact4' if sum(a[0]==74 for a in us)>=4 and diam>12 else 'guarded_model')
        rows.append({'index':i,'seed':rs[ARMS[0]]['sc2_seed'],'opening_option':deployed,'native_diameter':diam,**{a:v['outcome'] for a,v in rs.items()}})
    comparison={a:paired(rows,a,'region_guard') for a in ARMS[:-1]}
    assert len(rows)==64
    active=[r for r in rows if r['opening_option']=='glm_contact4']
    batches=[{a:paired(rows[k:j],a,'region_guard') for a in ARMS[:-1]} for k,j in ((0,22),(22,43),(43,64))]
    dev.n.write(D/'contact64_results.json',dict(complete=True,pairs=len(rows),comparisons=comparison,actually_selected=len(active),on_policy={a:paired(active,a,'region_guard') for a in ARMS[:-1]},batches=batches,rows=rows))
    print(comparison,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='init':init()
    elif sys.argv[1]=='run':
        assert (D/'contact64_protocol.json').is_file()
        dev.run(NAME,ARMS,1,64,7);report()
    elif sys.argv[1]=='report':report()
