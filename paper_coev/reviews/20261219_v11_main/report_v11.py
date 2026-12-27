"""No selection after sealing. The same opening is a single resampling cluster across training seeds."""
import csv
from collections import Counter
from itertools import combinations
import numpy as np
from paper_coev.coev_v10.report import combined,holm
from paper_coev.coev_v5.ledger_env import read_journal
from paper_coev.coev_v11.common import DIR,STARTS,read,sha,digest,require,exact
from seal_v11 import audit_records,audit_dev,result
from paper_coev.coev_v11.study import path
from paper_coev.coev_v11.contracts import KEYS,selected
from paper_coev.coev_v11.panels import MAIN,TEST
from paper_coev.coev_v11.evidence import tel
CO=('precommit','base','r1')
LABELS=dict(full='三轮双向协同',precommit='预定需求，训练后集中规划',base='初始库',r1='共用第一轮',r2='双向第二轮',
            replay='相同需求，训练时撤掉已学队友技能，使用双向终版部署')
def contrast(x):
    x=np.array(x,dtype=int)
    return dict(combined(x),saved=int((x>0).sum()),lost=int((x<0).sum()),net=int(x.sum()))

def mechanism(s):
    d=path(s)
    rows=[]
    forecast=read(d/'precommit.json')
    def executable(t):return {k:v for k,v in t.items() if k not in ['name','gap','feedback','handoff','falsifier']}
    for r in (1,2,3):
        h=read(d/f'full_plan{r}.json')['history']
        j=read(d/f'full_r{r}_job.json')['training']
        t=j['lib'][h['skill']]['task']
        stats=result(j['tag'])['stats']
        retained=0 if r==1 else stats.get('retained_'+rows[-1]['skill'],0)
        old_change=[c for c,k in h['plan'].items() if k.replace(h['skill'],'')!=h['previous'][c]]
        prior=next(p for p in forecast if p['skill']==t['skill'])
        rows.append(dict(h,stats=stats,task=t,retained_previous_agent_steps=retained,
              order_changed=t['skill']!=forecast[r-1]['skill'],different_spec=executable(t)!=executable(prior),
              old_roles_reassigned=old_change))
    return rows
def summarize():
    lock=read(DIR/'test_lock.json')
    done=read(DIR/'tests_complete.json')
    require(done==dict(n=len(lock['jobs']),sha=sha(DIR/'test_lock.json')) and lock['code_sha']==sha(DIR/'study.sha256')
            and lock['dev_sha']==sha(DIR/'dev_audit.json'),'not fully sealed')
    dev=audit_dev()
    require(digest(dev)==digest(read(DIR/'dev_audit.json')),'development changed')
    tests=audit_records(lock['jobs'],set())
    mechanism_rows={str(s):mechanism(s) for s in STARTS}
    panels={}
    with (DIR/'paired.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['panel','seed','arm','case','sc2_seed','hash','won','length','actions','cell','roster','M','F','R','parallel_FR','job'])
        for pn in TEST:
            scores={}
            strata={}
            usage={}
            groups={}
            changes={}
            for seed in STARTS:
                s=str(seed)
                mapping=lock['index'][pn][s]
                data={arm:result(tag) for arm,tag in mapping.items()}
                scores[s]={a:v['wins'] for a,v in data.items()}
                usage[s]=Counter()
                base=data['base']
                full=data['full']
                for a,r in data.items():
                    groups.setdefault(a,[]).append(r['outcomes'])
                    for i,e in enumerate(r['episodes']):
                        t=tel(e)
                        st=[t['skill_step_counts'].get(k,0) for k in KEYS]
                        w.writerow([pn,s,a,e['case_id'],e['seed'],e['initial_state_hash'],e['won'],e['ep_len'],
                            t['actions_sha256'],t['opening_cell'],t['roster'],*st,t['parallel_steps'],mapping[a]])
                        if a=='full':
                            used=sum(st)>0
                            changed=t['actions_sha256']!=tel(base['episodes'][i])['actions_sha256']
                            require(used or not changed,'off route mismatch')
                            usage[s].update(activated=int(used),changed=int(changed),together=int(t['parallel_steps']>0))
                            usage[s].update({k:int(v>0) for k,v in zip(KEYS,st)})
                        if a in ['full','base','r1','precommit']:
                            lay=e['spec_meta']['spawn_kind']
                            for grp in [lay,t['opening_cell'],t['roster'],t['roster']+'_'+lay]:
                                dest=strata.setdefault(grp,{}).setdefault(a,Counter())
                                dest.update(n=1,wins=e['won'],saved=int(full['outcomes'][i]>e['won']),lost=int(full['outcomes'][i]<e['won']))
            y={a:np.array(r,int) for a,r in groups.items()}
            keys=(*CO,'replay','r2','keep_MF','keep_MR','keep_FR') if pn==MAIN else CO
            for key in keys:changes[key]=contrast(y['full']-y[key])
            if pn==MAIN:
                require(np.array_equal(y['full'],y['keep_MFR']) and np.array_equal(y['base'],y['keep_base']),'factorial boundary')
                for a,b in combinations(KEYS,2):
                    c=next(k for k in KEYS if k not in [a,b])
                    def get(*mask):return y['keep_'+(''.join(k for k in KEYS if k in mask) or 'base')]
                    for cond in ((),(c,)):
                        mat=get(a,b,*cond)-get(a,*cond)-get(b,*cond)+get(*cond)
                        changes['interaction_'+a+b+'_given_'+(c if cond else 'base')]=combined(mat)
                for key,p in holm({k:changes[k]['conditional_sign_flip_p'] for k in CO}).items():
                    changes[key]['holm_p']=p
            panels[pn]=dict(n=int(y['full'].size),totals={a:int(x.sum()) for a,x in y.items()},
                scores=scores,stats=changes,usage=usage,strata=strata)
    p=panels[MAIN]
    loops={}
    for s,rows in mechanism_rows.items():
        loops[s]=[i+1 for i,r in enumerate(rows[1:],1) if r['retained_previous_agent_steps']>0 and
             (r['order_changed'] or r['different_spec']) and p['usage'][s].get(r['skill'],0)>0]
    ok=all(p['stats'][k]['ci95_pp'][0]>0 and p['stats'][k]['holm_p']<.05 and p['stats'][k]['positive']>=6 for k in CO)
    physical=Counter()
    unfinished=[]
    for file in DIR.rglob('*.steps'):
        try:physical.update(read_journal(file))
        except RuntimeError:unfinished.append(str(file))
    return dict(panels=panels,chain=loops,co_primary=ok,
        supported=ok and sum(bool(q) for q in loops.values())>=2,mechanisms=mechanism_rows,
        tests=tests,costs=dev['costs'],llm_calls=len(dev['calls']),unreported=sum(v['reported'] is None for v in dev['calls'].values()),
        physical_including_preflight=physical,incomplete_journals=unfinished,lock_sha=done['sha'])
def report(d):
    m=d['panels'][MAIN]
    verdict='预设判据通过，支持本场景与预算下的多轮协同收益。' if d['supported'] else '预设判据未全部通过，尚不能主张多轮双向协同有稳定增益。'
    lines=['# BiCoSkill V11 三轮协同实验','',f'**{verdict}**','',
           '神族 5v5，难度 7。每组八套独立基础库，同一批 512 个全新自然开局逐局配对。每套策略计入共用基础训练 45 万步与新增训练 55 万步。','',
           '| 方法 | 胜局 / 总局 | 胜率 |','|---|---:|---:|']
    for a,label in LABELS.items():
        w,n=m['totals'][a],m['n']
        lines.append(f'| {label} | {w}/{n} | {100*w/n:.2f}% |')
    lines+=['','## 完整方法与各对照的配对差异','',
        '| 对照 | 救回 | 丢掉 | 胜率差，百分点 | 交叉重采样 95% 区间 | 各种子净胜 | Holm p |',
        '|---|---:|---:|---:|---|---|---:|']
    for k,v in m['stats'].items():
        if k.startswith('interaction'):continue
        p=f"{v['holm_p']:.5g}" if k in CO else '诊断'
        lines.append(f"| {LABELS.get(k,k)} | {v['saved']} | {v['lost']} | {v['mean_pp']:+.2f} | {v['ci95_pp']} | {v['seed_net']} | {p} |")
    lines+=['','## 实际执行与分工','',
         '| 种子 | 技能顺序 | 集结局 | 前排局 | 远程局 | 前排与远程同帧 | 形成反馈链的轮次 |',
         '|---|---|---:|---:|---:|---:|---|']
    for s,rows in d['mechanisms'].items():
        u=m['usage'][s]
        lines.append(f"| {s} | {''.join(r['skill'] for r in rows)} | {u['M']} | {u['F']} | {u['R']} | {u['together']} | {d['chain'][s]} |")
    lines+=['','M 为分散开局集结，F 为前排战斗，R 为远程战斗。keep 表示在终版部署中只保留指定新增策略，其他队员回到冻结控制器。','',
        '## 特定阵容复验','',
        '神族随机生成环境中的镜像阵容，按两种出生布局均分。每个子组 64 个独立开局，每个开局配对 8 套训练结果。','',
        '| 阵容与布局 | 双向 | 预定 | 初始 | 第一轮 |','|---|---:|---:|---:|---:|']
    for roster in ['2s3z','3s2z']:
        for lay in ['reflect','surrounded']:
            name=roster+'_'+lay
            v=d['panels'][TEST[1]]['strata'][name]
            lines.append('| '+name+' | '+' | '.join(f"{v[a]['wins']}/{v[a]['n']}" for a in ('full','precommit','base','r1'))+' |')
    lines+=['','主检验比较预定课程、初始库和共同第一轮。区间同时重采样训练种子与开局。重复使用同一开局的八条记录在开局置换时一起翻转。保留组合的交互、重训和阵容细分仅用于解释。','',
        'GPT 调用按请求配置与事件记录核对。服务端未回显模型名的请求数为 '+str(d['unreported'])+'。方法、适用范围与判据见同目录 METHOD.md。']
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    d=summarize()
    text=report(d)
    exact(DIR/'results.json',d)
    (DIR/'V11_REPORT.md').write_text(text)
    print(text)
