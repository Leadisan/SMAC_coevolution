"""Compute paired development counts from the actual precommitted and adaptive routing tables."""
from pathlib import Path
from collections import Counter
import json,hashlib
from functools import lru_cache
from datetime import datetime
W=Path(__file__).resolve().parent
Y=W.parents[1]/'runs/bicoskill_v11_1m_s4100'
def read(p):return json.loads(p.read_text())
@lru_cache(maxsize=12)
def rows(t):
    root=Y/'jobs'/t
    job=read(root/'job.json')
    assert job['kind']=='dev' and job['panel'] in ['explore_192','confirm2_128'] and job['tag']==t
    data=(root/'result.json').read_bytes()
    assert hashlib.sha256(data).hexdigest()==read(root/'ok.json')['sha']
    rec=json.loads(data)
    assert all(e['strict_restart'] for e in rec['episodes'])
    return [(e['case_id'],e['seed'],e['initial_state_hash'],e['planner_telemetry']['opening_cell'],e['won']) for e in rec['episodes']]
def paired(a,b):
    assert all(u[:-1]==v[:-1] for u,v in zip(a,b,strict=True))
    return Counter(n=len(a),wins=sum(u[-1] for u in a),other=sum(v[-1] for v in b),
      saved=sum(u[-1]>v[-1] for u,v in zip(a,b)),lost=sum(u[-1]<v[-1] for u,v in zip(a,b)),
      net=sum(u[-1]-v[-1] for u,v in zip(a,b)))
def deployed(p):
    g={code:rows(t) for code,t in p['grid'].items()}
    plan=p['history']['plan']
    r=[g[plan[u[-2]]][i] for i,u in enumerate(g[''])]
    assert sum(v[-1] for v in r)==p['history']['from_prior']['wins'] and len(r)==192
    paired(r,g[''])
    return r
def main():
    out={}
    agg={}
    def count(k,x,y):
        q=paired(x,y)
        agg.setdefault(k,Counter()).update(q)
        return q
    first=None
    for d in sorted(Y.glob('seeds/s*/decisions')):
        p=read(d/'full_plan1.json')
        assert read(d/'precommit_plan1.json')==p
        r1=deployed(p)
        if first is None:first=r1
        paired(first,r1)
        result={'base':count('first_vs_base',r1,rows(p['grid']['']))}
        answers={}
        for a in ('full','precommit'):
            q=read(d/(a+'_plan2.json'))
            z=q['history']
            direct=count(a+'_role',rows(q['unit']['new']),rows(q['unit']['old']))
            answers[a]=deployed(q)
            diff=count(a+'_vs_first',answers[a],r1)
            assert all(diff[k]==z['from_prior'][k] and direct[k]==z['unit'][k] for k in ['n','net','saved','lost','wins'])
            result[a]=dict(direct=direct,vs_first=diff,skill=z['skill'],plan=z['plan'])
        result['vs_pc']=count('full_vs_precommit',answers['full'],answers['precommit'])
        out[d.parent.name]=result
    assert len(out)==8
    print(agg)
    title='V11 第二轮开发集配对复算'
    text=['# '+title,'',datetime.now().astimezone().strftime('复算时间 %Y-%m-%d %H:%M:%S %z。'),
          '八个种子共用 192 个开局，每局根据开局可见分区查表选择已实际评估的技能组合，逐条核对开局、初态哈希和原始结果文件。这里使用了选择部署的开发数据，不能代替独立盲测。','',
          '| 种子 | 初始库 | 第一轮 | 第二轮预定 | 第二轮双向 | 双向相对预定救回 | 丢掉 | 净胜 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s,v in out.items():
        a=v['base'];q=v['vs_pc']
        text.append(f"| {s} | {a['other']} | {a['wins']} | {q['other']} | {q['wins']} | {q['saved']} | {q['lost']} | {q['net']:+d} |")
    a=agg['first_vs_base'];q=agg['full_vs_precommit']
    text.append(f"| 总计 | {a['other']} | {a['wins']} | {q['other']} | {q['wins']} | {q['saved']} | {q['lost']} | {q['net']:+d} |")
    x=agg['full_role'];z=agg['full_vs_first']
    text+=['',f"双向组完成第二轮分场景重排后，相对共同第一轮救回 {z['saved']} 局、丢掉 {z['lost']} 局，净增 {z['net']} 胜。",'',
        f"另一个每种子 128 局的开发面板检验在第一轮部署中广泛增加新角色的影响。双向组由 {x['other']}/{x['n']} 降为 {x['wins']}/{x['n']}，配对救回 {x['saved']} 局、丢掉 {x['lost']} 局。两个面板的开局不同，不能把两项净胜相减来估计重规划的价值。",'','[逐种子明细](second_round.json)']
    (W/'second_round.json').write_text(json.dumps(dict(seeds=out,total=agg),indent=2)+'\n')
    (W/'ROUND2.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
