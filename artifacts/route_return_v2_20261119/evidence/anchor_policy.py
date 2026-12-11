"""Audit checkpoints at the exact eleven previously executed development fork states."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from prior import EVAL, HERE, META, OLD, ROOT, load, read, sha, write

sys.path[:0]=[str(EVAL),str(OLD/'learning')]
from evaluate import CONTRACT, NATIVE, memory_key
from route_runtime import RouteMatch, RoutePolicy

LEARNING=HERE.parent/'learning'
STATES=HERE/'captured'
SPEC=importlib.util.spec_from_file_location('new_route_runtime', LEARNING/'route_runtime.py')
new=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(new)

class Capture(RoutePolicy):
    def act(self,obs,mask,rng,deterministic):
        a,lp,h=super().act(obs,mask,rng,deterministic)
        self.record=dict(obs=obs.tolist(),pre_h=h.tolist(),mask=mask.astype(bool).tolist(),
                         cd=self.cd,target=self.target,prior_accepted_move=self.prior_accepted_move,
                         hidden_after=self.last['hidden_after_sha256'])
        return a,lp,h

def capture(arm,scene):
    cases=[(i,c) for i,c in enumerate(read(HERE/'anchors.json')) if c['arm']==arm and c['scene']==scene]
    ids={c['step']:i for i,c in cases}
    ref,result,_=load(arm,scene)
    manifest=read(EVAL/'development_manifest.json')
    scenario=manifest['episodes'][scene-1]
    policy=Capture(mode='parent' if arm=='injured_parent_172' else 'heuristic')
    with tempfile.TemporaryDirectory(dir=STATES) as tmp:
        match=RouteMatch(scenario,manifest['env_args'],tmp,read(CONTRACT),policy,plan='injured',rng_seed=scenario['sc2_seed'])
        try:
            assert match.initial_state_sha256==result['episode']['initial_state_sha256']
            for step in range(1,max(ids)+1):
                manager=memory_key(match.manager)
                before=match.payload
                row,_=match.step()
                row['manager_sha256']=manager
                compare=ref[step-1]
                for k in (*META,'actions','option_end'):
                    assert row.get(k)==compare.get(k),(scene,step,k)
                if step not in ids:continue
                assert row['route_eligible']
                i=ids[step]
                inputs=new.route_inputs(before,row['owner'],row['target'])
                assert inputs['lower']==row['route_lower_moves']
                raw=read(next((HERE/'games'/f'{i:02}').glob('action-*/result.json')))
                assert raw['anchor']['before_sha256']==row['before_sha256']
                assert raw['anchor']['manager']==manager and raw['anchor']['hidden']==row['parent_hidden_before_sha256']
                write(STATES/f'{i:02d}.json',dict(scene=scene,step=step,arm=arm,index=i,verified_steps=step,
                      before_sha256=row['before_sha256'],manager_sha256=manager,inputs=inputs,**policy.record))
        finally:match.close()

def collect():
    STATES.mkdir(exist_ok=True)
    jobs=sorted({(c['arm'],c['scene']) for c in read(HERE/'anchors.json')})
    def worker(key):
        arm,scene=key
        with (STATES/f'{arm}-{scene}.log').open('w') as f:
            p=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'capture',arm,str(scene)],cwd=ROOT,
                  env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                           OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            raise RuntimeError((STATES/f'{arm}-{scene}.log').read_text(errors='replace')[-1200:])
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(worker,jobs))

def zero():
    return new.RoutePolicy('learned',{'kind':new.KIND,'base_sha256':new.BASE_SHA,
                           'weight':np.zeros((new.ACTIONS,new.FEATURE_DIM)).tolist(),'bias':np.zeros(new.ACTIONS).tolist()})

def score_one(policy,s):
    obs=np.array(s['obs'],np.float32)
    mask=np.array(s['mask'],bool)
    u=s['inputs']
    policy.inputs=dict(standing=u['standing'],lower=u['lower'],
             projected={int(k):v for k,v in u['projected'].items()},margins={int(k):v for k,v in u['margins'].items()})
    policy.base.hidden=np.array(s['pre_h'], np.float32)
    policy.cd=s['cd'];policy.target=s['target'];policy.prior_accepted_move=s['prior_accepted_move']
    action,lp,_=policy.act(obs,mask,np.random.default_rng(0),True)
    z=policy.last
    assert z['hidden_after_sha256']==s['hidden_after'] and z['compete']
    logits=z['route_prior_logits']+policy.weight@z['route_features']+policy.bias
    assert np.all(np.isfinite(logits))
    score=np.where(mask,logits,-1e9)
    probs=np.exp((score-score.max()).astype(np.float64))
    probs/=probs.sum()
    assert int(probs.argmax())==action and np.isclose(np.log(probs[action]),lp)
    return int(action),int(z['rule_choice']),probs

def score_all(models):
    result=read(HERE/'controlled.json')
    states=[read(p) for p in sorted(STATES.glob('*.json'))]
    assert len(states)==len(result['cases'])==11
    for arm,path in models.items():
        receipt=read(path.with_name('summary.json'))
        initial=path.parent/'checkpoints/v0.json'
        assert receipt['final_head_sha256']==sha(path) and receipt['initial_head_sha256']==sha(initial)
        assert not np.any(read(initial)['weight']) and not np.any(read(initial)['bias'])
        assert receipt['environment_steps']==4096 and receipt['base_policy_sha256']==new.BASE_SHA
        assert arm==f"{receipt['arm']}_{receipt['seed']}"
    jobs={arm:new.RoutePolicy.load(path) for arm,path in models.items()}
    jobs={'zero':zero(),**jobs}
    summary={}
    records={}
    for arm,policy in jobs.items():
        values=[]
        for c,s in zip(result['cases'],states):
            assert c['before']==s['before_sha256']
            action,rule,probs=score_one(policy,s)
            if arm=='zero':assert action==rule
            options=c['options']
            fork={q['a']:q for q in options}
            legal={i for i,m in enumerate(s['mask']) if m}
            success={a for a,q in fork.items() if q['safer'] and q['recovered']}
            safe4={a for a in success if fork[a]['alive4']}
            unknown_exposure={a for a,q in fork.items() if q['actual'] is None}
            untested=legal-set(fork)
            # An unexecuted direction might lower observed coverage despite its forecast.
            # Nonmovement cannot satisfy the first accepted-move clause of the frozen joint criterion.
            upper_uncertain={a for a in untested if 2<=a<=5}|{a for a in unknown_exposure if a!=1 and fork[a]['recovered']}
            mass=lambda ids:float(sum(probs[i] for i in ids))
            values.append(dict(scene=c['scene'],step=c['step'],legal=sorted(legal),verified_actions=sorted(fork),
               unexecuted=sorted(untested),unknown_exposure=sorted(unknown_exposure),success=sorted(success),success_alive4=sorted(safe4),
               greedy=action,rule=rule,rule_diff=action!=rule,greedy_verified_joint=action in success,
               greedy_verified_joint_alive4=action in safe4,greedy_untested=action in untested,greedy_unknown_exposure=action in unknown_exposure,
               confirmed_mass=mass(success),confirmed_alive4_mass=mass(safe4),rule_mass=float(probs[rule]),
               unknown_exposure_mass=mass(unknown_exposure),untested_mass=mass(untested),potentially_success_unknown_mass=mass(upper_uncertain),
               probs={i:float(probs[i]) for i in sorted(legal)}))
        useful=[v for v in values if v['success']]
        def aggregate(group):
            return dict(n=len(group),n_scenes=len({v['scene'] for v in group}),
                   sum_confirmed_mass=sum(v['confirmed_mass'] for v in group),
                   mean_confirmed_mass=float(np.mean([v['confirmed_mass'] for v in group])),
                   mean_alive4_mass=float(np.mean([v['confirmed_alive4_mass'] for v in group])),
                   mean_rule_mass=float(np.mean([v['rule_mass'] for v in group])),
                   mean_untested_mass=float(np.mean([v['untested_mass'] for v in group])),
                   mean_unknown_exposure_mass=float(np.mean([v['unknown_exposure_mass'] for v in group])),
                   mean_potentially_success_unknown_mass=float(np.mean([v['potentially_success_unknown_mass'] for v in group])),
                   greedy_diff=sum(v['rule_diff'] for v in group),greedy_success=sum(v['greedy_verified_joint'] for v in group),
                   greedy_untested=sum(v['greedy_untested'] for v in group),greedy_unknown_exposure=sum(v['greedy_unknown_exposure'] for v in group),
                   greedily_changed_cases=[[v['scene'],v['step'],v['rule'],v['greedy']] for v in group if v['rule_diff']])
        summary[arm]=dict(all=aggregate(values),with_verified_success=aggregate(useful))
        records[arm]=values
    name='anchor_zero.json' if not models else 'anchor_policy.json'
    write(HERE/name,dict(scope='Post-training mechanism diagnosis on 11 development states from 5 scenes; every counterfactual endpoint used the same frozen downstream continuation. Weighted probabilities are diagnostic action mass, not independent empirical win or joint rates. All legal actions scored, only previously forked actions have native outcomes.',runtime_sha256=sha(LEARNING/'route_runtime.py'),
          controlled_sha256=sha(HERE/'controlled.json'), state_sha256={p.name:sha(p) for p in sorted(STATES.glob('*.json'))},
          checkpoint_sha256={arm:sha(p) for arm,p in models.items()}, n_states=11,n_legal=sum(len(x['legal']) for x in records['zero']),
          n_executed=sum(len(x['verified_actions']) for x in records['zero']),n_untested=sum(len(x['unexecuted']) for x in records['zero']),
          n_unknown_exposure=sum(len(x['unknown_exposure']) for x in records['zero']),summary=summary,records=records))
    if models:
        lines=['# 同一开发前缀上的训练前后动作诊断','',
            '对 5 个旧开发开局的 11 个相同决策复原公开观测、合法动作及原走位器循环记忆。每个决策等权。71 个状态与合法动作组合中，37 个已在相同后续控制器下原生复演，34 个尚无对应分支，已复演的 7 个组合无法判读下一拍覆盖。7 个决策中至少有一条已验证联合成功的分支，6 个决策中至少一条联合成功且追猎者四拍末存活。','',
            '联合成功要求实测降覆盖，且同一技能内向原目标提交攻击并观察到武器冷却重置。每个状态先加总所有已验证成功动作的采样概率，再在状态间取均值。确定性部署取概率最大的合法动作。表内概率用来解释策略在这批开发前缀上如何选择方向。','',
            '| 方向策略 | 成功动作概率（11 个状态） | 成功动作概率（有成功分支的 7 个状态） | 四拍仍活的成功动作概率（11 个状态） | 未复演动作概率 | 贪心与强规则不同 | 贪心选中已验证成功 |','|---|---:|---:|---:|---:|---:|---:|']
        for arm,g in summary.items():
            r=g['all']
            lines.append(f"| {arm} | {r['mean_confirmed_mass']:.2%} | {g['with_verified_success']['mean_confirmed_mass']:.2%} | {r['mean_alive4_mass']:.2%} | {r['mean_untested_mass']:.2%} | {r['greedy_diff']}/11 | {r['greedy_success']}/11 |")
        lines+=['','同一开发局可以贡献多个状态。开发第 3 局第 26 步为事先选定的分岔。该状态的强规则选方向 4，复演支持方向 3 到达联合成功。开发第 8 局第 17 步的强规则已经选择了联合成功的方向 2。','',
            '| 方向策略 | 第 3 局第 26 步给方向 3 的概率 | 贪心方向 | 第 8 局第 17 步给方向 2 的概率 | 贪心方向 |','|---|---:|---:|---:|---:|']
        for arm,rows in records.items():
            a=next(r for r in rows if (r['scene'],r['step'])==(3,26))
            b=next(r for r in rows if (r['scene'],r['step'])==(8,17))
            lines.append(f"| {arm} | {a['probs'][3]:.2%} | {a['greedy']} | {b['probs'][2]:.2%} | {b['greedy']} |")
        lines+=['','[逐状态合法动作、采样概率及原生结果覆盖](anchor_policy.json) · [单动作控制分支](controlled.json)']
        (HERE/'ANCHOR_POLICY.md').write_text('\n'.join(lines)+'\n')
    print({arm:(r['all']['mean_confirmed_mass'],r['all']['greedy_diff']) for arm,r in summary.items()})
if __name__=='__main__':
    task=sys.argv[1]
    if task=='capture':capture(sys.argv[2],int(sys.argv[3]))
    elif task=='collect':collect()
    elif task=='zero':score_all({})
    elif task=='score':
        models={}
        for arg in sys.argv[2:]:
            key,path=arg.split('=',1);models[key]=Path(path)
        assert len(models)==6
        score_all(models)
