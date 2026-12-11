"""Complete the fixed 2x2 on exactly the same 300 seeded openings; no refitting or arm selection."""
from concurrent.futures import ProcessPoolExecutor
import random
from runner import HERE,BASE,native,job
from confirmation import STAGES,reuse
from inspect_pairs import audit
from final_report import paired_sign,wilson
ARMS=(BASE,'initiative','dispatch','combined')
def register():
    freeze=native.read(HERE/'freeze.json')
    native.write(HERE/'attribution_preregister.json',dict(arms={a:freeze['arms'][a] for a in ARMS},manifests={s:native.sha(native.manifest(s)) for s in STAGES},primary_results_seen_at_registration=False,primary_still_running_at_registration=True,registered_at=native.utc(),selection='complete every pre-frozen arm on every episode, irrespective of any trial outcomes',runner_sha=native.sha(HERE/'attribution.py')))
def batch(jobs):
    scheme=native.read(HERE/'attribution_preregister.json');assert native.sha(HERE/'attribution.py')==scheme['runner_sha']
    with reuse():
        for s,a,i in jobs:
            assert a in ('initiative','dispatch') and scheme['arms'][a]==native.sha(native.arm_path(a))
            assert scheme['manifests'][s]==native.sha(native.manifest(s))
            job((s,a,i))
def run():
    assert (HERE/'confirmation_rows.json').is_file() and (HERE/'parity_report.json').is_file()
    jobs=[(s,a,i) for i in range(1,101) for s in STAGES for a in ARMS[1:3] if not (native.home(s,a,i)/'complete.json').exists()]
    chunks=[jobs[j:j+10] for j in range(0,len(jobs),10)]
    with ProcessPoolExecutor(9) as pool:
        for i,_ in enumerate(pool.map(batch,chunks),1):
            if i%10==0:print('chunks complete',i,flush=True)
def finish():
    data=audit(STAGES,list(ARMS),100,'attribution')
    rows=native.read(HERE/'attribution_rows.json')
    games={}
    for row in rows:games.setdefault(row['seed'],{})[row['arm']]=int(row['outcome']=='win')
    assert len(games)==300 and all(len(x)==4 for x in games.values())
    a,b,c,d=ARMS
    curves={'skill_on_original':(b,a),'skill_on_tree':(d,c),'tree_on_original':(c,a),'tree_on_skill':(d,b),'combined_vs_original':(d,a)}
    rng=random.Random(786241)
    def summarize(values):
        bs=sorted(sum(rng.choices(values,k=300))/3 for _ in range(10000))
        return dict(diff_wins=sum(values),points=sum(values)/3.,ci95_points=[bs[250],bs[9749]])
    def pair(hi,lo):
        vals=[v[hi]-v[lo] for v in games.values()]
        g=vals.count(1);l=vals.count(-1)
        return dict(**summarize(vals),gains=g,losses=l,p_exact=paired_sign(g,l))
    out={k:pair(*v) for k,v in curves.items()}
    inter=[v[d]-v[c]-v[b]+v[a] for v in games.values()]
    out['interaction']=dict(**summarize(inter),formula='combined - dispatch - initiative + baseline',difference_value_counts={str(x):inter.count(x) for x in range(-2,3)})
    native.write(HERE/'attribution_effects.json',out)
    names={a:'原库',b:'提前补位',c:'已有技能调用树',d:'组合'}
    lines=['## 同一批 300 个开局的完整四臂对照','','四臂均在 24 局试验前冻结。正式两臂确认结束前另行登记补跑两条单线，用同一批原生基线与组合的回放配对。','',
           '| 方案 | 三组胜局 / 100 | 合计胜率 | 相比原库翻胜 / 丢胜 | 真正改变联合动作的局数 |','|---|---|---|---|---|']
    for arm in ARMS:
        wins=sum(v[arm] for v in games.values())
        counts=[sum(v[arm] for seed,v in games.items() if base<=seed<base+100) for base in (283300000,283301000,283302000)]
        if arm==a:gain=loss=changed=0
        else:
            rec=data['pooled'][arm];gain=rec['gain'];loss=rec['loss'];changed=rec['changed']
        lines.append(f"| {names[arm]} | {'、'.join(map(str,counts))} | {wins}/300（{wins/3:.1f}%） | {gain} / {loss} | {changed} |")
    lines+=['','差值按同一开局计算。相对原库，单用提前补位变化 {:+.2f} 个百分点，单用树变化 {:+.2f} 个百分点。在相同旧库树上再加入新技能，变化 {:+.2f} 个百分点。在相同新技能上再加树，变化 {:+.2f} 个百分点。四臂交互为 {:+.2f} 个百分点，按对局配对重采样的 95% 区间 {:+.2f} 至 {:+.2f}。交互衡量一个改动的收益是否随另一个改动而变化。'.format(out['skill_on_original']['points'],out['tree_on_original']['points'],out['skill_on_tree']['points'],out['tree_on_skill']['points'],out['interaction']['points'],*out['interaction']['ci95_points'])]
    p=HERE/'本轮神族双线结果.md';s=p.read_text().split('\n## 同一批 300 个开局的完整四臂对照')[0].rstrip()+'\n\n'+'\n'.join(lines)+'\n';p.write_text(s)
    print(out['interaction'])
if __name__=='__main__':
    import sys
    {'register':register,'run':run,'finish':finish}[sys.argv[1]]()
