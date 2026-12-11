"""A fresh untouched 36-opening follow-up of an existing-library timing tree, with three arms."""
from concurrent.futures import ProcessPoolExecutor
from runner import HERE,OLD,native,BASE,job
from confirmation import reuse
from inspect_pairs import entire,compare,summarize
from bridge.scenarios import generate_manifest,validate_manifest
STAGES=('recheckA','recheckB','recheckC')
NEW='consensus_tree';ARMS=(BASE,'dispatch',NEW)
def freeze():
    boot=native.read(HERE/'tree_seed_stability.json')
    trees=[v['tree'] for v in boot['replicas'].values()]
    for t in trees:
        assert t['feature']=='foes' and t['threshold']==3 and t['left']['value']==0 and t['right']['value']>0 and 'feature' not in t['left'] and 'feature' not in t['right']
    # All three trees agree on both sides and rank all simultaneous valid packages equally.
    canonical=dict(feature='foes',threshold=3,left=dict(n=3,value=0),right=dict(n=3,value=1))
    native.write(HERE/'consensus_checkpoint.json',dict(tree=canonical,votes=[31,53,79],meaning='n = voting bootstrap trees, all thresholds and decisions agree; equal-score ties follow original dispatch',development=native.sha(HERE/'tree_seed_stability.json')))
    files=native.read(native.arm_path('dispatch'))['sources'].copy()
    for name in ('consensus_policy.py','consensus_checkpoint.json','bootstrap_tree.py','reconsider.py'):
        files.update(native.frozen(HERE/name))
    native.write(native.arm_path(NEW),dict(module=str((HERE/'consensus_policy.py').relative_to(native.ROOT)),variant=NEW,sources=files))
    env=native.read(native.manifest('learn'))['env_args'];seen=set();hashes=set()
    for d in (OLD/'manifests',HERE/'manifests',HERE.parents[1]/'races_20261121/protoss/manifests'):
        for p in d.glob('*.json'):
            if p.stem in STAGES:continue
            for e in native.read(p)['episodes']:seen.add(e['sc2_seed']);hashes.add(e['sha256'])
    for k,s in enumerate(STAGES):
        m=generate_manifest(env,12,284300000+k*1000);validate_manifest(m)
        for e in m['episodes']:
            assert e['sc2_seed'] not in seen and e['sha256'] not in hashes
            seen.add(e['sc2_seed']);hashes.add(e['sha256'])
        native.write(native.manifest(s),m)
    native.write(HERE/'reconsider_freeze.json',dict(arms={a:native.sha(native.arm_path(a)) for a in ARMS},manifests={s:native.sha(native.manifest(s)) for s in STAGES},selection='three development bootstraps agree, keep only at least four visible enemies, no new support skill',at=native.utc()))
def batch(jobs):
    f=native.read(HERE/'reconsider_freeze.json')
    with reuse():
        for s,a,i in jobs:
            assert native.sha(native.arm_path(a))==f['arms'][a] and native.sha(native.manifest(s))==f['manifests'][s]
            job((s,a,i))
def run():
    jobs=[(s,a,i) for i in range(1,13) for s in STAGES for a in ARMS if not (native.home(s,a,i)/'complete.json').exists()]
    chunks=[jobs[i:i+6] for i in range(0,len(jobs),6)]
    with ProcessPoolExecutor(3) as p:
        for _ in p.map(batch,chunks):pass
def finish():
    cases=[];rows=[];names={BASE:'基线','dispatch':'上一轮调用树',NEW:'三种子一致的新树'}
    for s in STAGES:
        for i in range(1,13):
            options={a:entire(HERE,s,a,i) for a in ARMS}
            for a in ARMS:
                ep,_,path=options[a];rows.append(dict(seed=ep['sc2_seed'],arm=a,outcome=ep['outcome'],initial=ep['initial_state_sha256'],scenario=ep['scenario_sha256'],result_path=str(path.relative_to(HERE)),split=s))
            pair={name:compare(options[lo],options[hi]) for name,hi,lo in [('new_vs_oldtree',NEW,'dispatch'),('oldtree_vs_inc','dispatch',BASE),('new_vs_inc',NEW,BASE)]}
            cases.append(dict(split=s,**pair))
    summary={k:summarize([r[k] for r in cases]) for k in ('new_vs_oldtree','oldtree_vs_inc','new_vs_inc')}
    native.write(HERE/'reconsider_rows.json',rows)
    native.write(HERE/'reconsider_audit.json',dict(summary=summary,cases=cases))
    lines=['# 神族已有技能调用树 · 第二轮独立小复验','','仅更换同一套现有技能的调用树，执行者、目标选择逻辑与底层规则保持同版。三种子在开发开局整局重采样后均要求至少看见四个敌人，移除了第一轮树的额外射程余量限制。三个方案在三组各 12 个全新开局分别完成原生整局。','',
    '| 方案 | 三组胜局 / 12 | 合计 | 相比原库挽回 / 丢胜 | 与原库有实际动作分歧 |','|---|---|---|---|---|']
    for a in ARMS:
        counts=[sum(r['outcome']=='win' and r['arm']==a and r['split']==s for r in rows) for s in STAGES]
        pair=summary['new_vs_inc' if a==NEW else 'oldtree_vs_inc'] if a!=BASE else dict(gain=0,loss=0,changed=0)
        lines.append(f"| {names[a]} | {'、'.join(map(str,counts))} | {sum(counts)}/36 | {pair['gain']} / {pair['loss']} | {pair['changed']} |")
    x=summary['new_vs_oldtree'];lines+=['',f"直接比较新旧两棵树，36 局中 {x['changed']} 局出现不同的联合命令。新树相对旧树挽回 {x['gain']} 局、丢胜 {x['loss']} 局。新树接受调用 {x['tree_accept']} 局。调用数量和整局收益分别报告。",'','此轮开发假设来自独立于本面板的整局重采样。一次 36 局的小复验用于筛选下一次研究方向，不用于更新现用部署。']
    (HERE/'神族旧库调用树第二轮复验.md').write_text('\n'.join(lines)+'\n')
    print(summary)
if __name__=='__main__':
    import sys
    {'freeze':freeze,'run':run,'finish':finish}[sys.argv[1]]()
