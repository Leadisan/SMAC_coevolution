"""Read-only export of accepted application prompts, structured responses and JSON schemas."""
from pathlib import Path
from hashlib import sha256
import json,html
import re
from collections import Counter

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]/'runs/bicoskill_v14_1m_s7100'
ROOT=RUN/'calls'
LINK='../../runs/'+RUN.name+'/calls/'
esc=html.escape
def pretty(x):return json.dumps(x,ensure_ascii=False,indent=2)
def digest(x):return sha256(x.encode()).hexdigest()
def read(f):return json.loads(f.read_bytes())

STEPS=[
  ('survey_demand_s7400_adaptive_2','选择要读的对局','输入含基础队伍和继承集结队伍的配对统计、轨迹索引和可达状态变化。返回 requests，决定下一次具体给模型看哪四条轨迹。'),
  ('draft_demand_s7400_adaptive_2','从轨迹起草训练任务','上一步选择的四局逐步记录进入 investigation。此时伤员轮换在 a，健康队友支援在 b。'),
  ('demand_s7400_adaptive_2','检查分工后确定训练任务','输入 proposed 是原候选，replayed 是两项规则在 192 个开发开局的回放。这里重新排序，伤员轮换变为 b，后续试训按本次输出执行。'),
  ('continue_deploy_s7400_D_2','根据真实 PPO 试训选择续训对象','两个候选各在真实环境中试训 32,768 步。模型看到的是试训统计和同开局评估。这里的小写 b 是技能候选，D 是论文实验组，选择续训不等于最终部署。')]
def load(label):
    root=ROOT/label
    a=read(root/'accepted.json')
    folder=root/a['attempt']
    result=read(folder/'result.json')
    p=(folder/'prompt.txt').read_text()
    out=(folder/'response.json').read_text()
    schema=(folder/'schema.json').read_text()
    req=read(folder/'request.json')
    canonical=lambda x:digest(json.dumps(json.loads(x),sort_keys=True,separators=(',',':'),ensure_ascii=True))
    assert digest(p)==result['prompt_sha256']==req['prompt_sha256'] and json.loads(out)==a['answer']
    assert canonical(schema)==req['schema_sha256']==result['schema_sha256']
    assert canonical(out)==result['response_sha256']
    assert result['model_requested']==a['model_requested']=='gpt-6.3-astra'
    assert result['effort']==a['effort']=='high' and result['status']=='complete'
    return dict(label=label,p=p,out=out,schema=schema,base=LINK+label+'/'+a['attempt']+'/',
                attempt=a['attempt'],usage=a['usage'],model=result['model_requested'],reported=result['model_reported'],
                hashes=dict(prompt=digest(p),response=digest(out),schema=digest(schema)))
def split(row):
    p=row['p']
    i=p.index('{')
    return p[:i],json.loads(p[i:])
def links(row):
    return ' · '.join(f"[{n}]({row['base']}{f})" for n,f in [('原始输入','prompt.txt'),('原始输出','response.json'),('格式约束','schema.json')])
def block(s,lang='json'):
    return '\n```'+lang+'\n'+s.rstrip()+'\n```\n'
def section(t,s,opened=False):
    return '<details'+(' open' if opened else '')+'><summary>'+esc(t)+'</summary><pre>'+esc(s)+'</pre></details>'
def viewer(rows):
    a,b,c,d=[split(row)[1] for row in rows]
    tr=b['investigation']['requested_public_trajectories']['traces']
    assert [x['index'] for x in tr]==[110,111,124,139]
    example=tr[-1]['rows'][15:18]
    assert c['proposed']==json.loads(rows[1]['out']) and d['proposals']==json.loads(rows[2]['out'])
    assert b['investigation']['analysis']==json.loads(rows[0]['out'])
    answer=json.loads(rows[3]['out'])
    assert answer['choice']=='b'
    assert d['paired']['b']['outcomes']['all']==dict(n=128,wins=95,net=8,saved=9,lost=1)
    ex='\n'.join(example)
    decoded='第 139 号开局有 3 名追猎者和 2 名狂热者。编号从 0 开始。第 15 步，1、2 号的合法攻击掩码都是 02，都能攻击敌 1。第 16 步的 00000 表示五人都由基础策略控制，a4422 表示 0 号攻击敌 4，1、2 号向东，3、4 号向北。5320 表示 5 人存活、3 人有合法攻击、最多 2 人可打同一目标、0 名远程单位进入暴露区。从第 16 到 17 步，1 号的生命和护盾分数均值由 0.444 降至 0.231。这条原轨迹还没有新技能。它说明有机会尝试换位，不能说明东移导致受伤或撤退能救回此局。'
    title='V14 · s7400 第二轮从选取轨迹到选择续训的四次 LLM 调用'
    note='请求 gpt-6.3-astra，推理强度 high。服务未回显实际后端型号。此处展示实验程序提交的完整任务提示、结构化输出及输出格式约束。下文中文为阅读说明，模型收到的实验指令和数据均为英文与数字。每个阶段都是独立会话。'
    guide=[
      '前三次由 C、D 共用，第四次是 D 的续训选择。四次都有手工历史经验提示。部署重排和下一轮需求另有调用。本页只展示已经发生的决策。原始文件按字节核验，结构化回复和格式约束另按规范化 JSON 核对请求与完成回执。',
      '模型先看到 192 对开局的索引。它调阅了编号 110、111、124、139 的集结队伍逐步记录，依次对应同负、同胜、救回、丢掉。这一次没有调出同开局的基础队伍逐步记录。回答里的 39 局同胜和 13 局同负只适用于 91 局宽阵型。全 192 局有 115 局同胜、38 局同负、31 局救回、8 局丢掉。',
      '伤员轮换在初稿排 a，复核后排 b，执行字段相同。健康支援从 b 调至 a，定向采样由宽阵型 3s2z 放宽至宽阵型且正好三名追猎者，allies 从 3 加到 4，focus 从 4 降到 2。固定轨迹回放只验证接管机会。',
      '候选 b 的规则最多同时接管一名受伤的追猎者，每人累计最多八步。away 和 consensus 提供方向和目标提示，具体动作由底层策略决定。模型写下的“健康队友应维持火力”在这里是一个预测，该技能无法给健康队友派发动作。',
      '试训中 b 对比原队伍为 95 胜对 87 胜，救回 9 局、丢掉 1 局。107 局接管，105 局可观察接手后第八步。平均多保留 0.040 的自身生命和护盾综合值，同时队伍能共同攻击同一目标的人数平均少 0.095。a 的局部指标是团队交换，量纲不同。选择续训后，代码沿用候选的采样和奖励，文字中的预测不会自动改写这些约束。']
    ix=a['context']['actual_performance']['paired_effect']['groups']
    assert [(ix[g]['wins']-ix[g]['saved'],ix[g]['n']-ix[g]['wins']-ix[g]['lost']) for g in ('wide','all')]==[(39,13),(115,38)]
    assert all(c['proposed']['a'][p]==d['proposals']['b'][p] for p in ('sample','metric','rules','reward'))
    md=['# '+title,'',note,'','[单文件交互阅读版](S7400.html) · [全部已验收请求目录](ALL_CALLS.md) · [原始文件校验](export.json)','',
        '| 步骤 | 模型实际收到的输入和给出的回答 | 请求记录的输入 token |','|---|---|---:|']
    page=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BiCoSkill V14 · s7400</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#182f47;font:16px/1.7 system-ui,"Noto Sans CJK SC",sans-serif}
main,nav{margin:auto;max-width:1200px;padding:20px}main{padding-top:36px}
nav{position:sticky;top:0;background:#f2f5f8ef;border-bottom:1px solid #ccdae6;display:flex;gap:8px;overflow:auto;z-index:1}
nav a{border:1px solid #b7ceda;background:white;color:#09594c;text-decoration:none;padding:7px 14px;border-radius:8px;white-space:nowrap}
header{padding:0 5px}h1{font-size:clamp(24px,4vw,36px);line-height:1.3;margin:.5em 0}h2{margin:5px 0 13px;font-size:22px}
small{letter-spacing:.05em;color:#106758;font-weight:700}section{border-radius:14px;margin:22px 0;background:#fff;padding:clamp(13px,3vw,28px);border:1px solid #d9e2e9;scroll-margin-top:calc(90px + 1rem)}
summary{cursor:pointer;color:#193d64;padding:9px 12px;border-radius:6px;background:#edf4fb;font-weight:600}
details{margin:10px 0}pre{font:14px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;overflow:auto;max-height:68vh;margin:6px 0;padding:16px;background:#f6f8fb;border:1px solid #dde8f0;border-radius:6px}
.out summary{background:#ddf4ec;color:#096453}.out pre{background:#f3fbf9}aside{border-left:3px solid #19866f;padding:5px 14px;margin:15px 0;background:#f2faf7}p{margin:10px 0}b{color:#0d6856}
</style><main><header><small>BiCoSkill　/　SMACv2　/　PROTOSS 5v5</small><h1>'''+title+'</h1><p>'+note+'</p><p>蓝色为输入，绿色为模型输出。每一步都保留逐字原文，可以展开查看全部数据，使用浏览器查找具体字段。</p></header><nav>']
    for i,(_,t,_) in enumerate(STEPS,1):
        page.append(f'<a href="#step{i}">{i:02d}　{t}</a>')
        md.append(f'| {i}　{t} | {links(rows[i-1])} | {rows[i-1]["usage"]["input_tokens"]:,} |')
    page.append('</nav><section><h2>哪些内容实际进入训练</h2>'+''.join('<p>'+esc(line)+'</p>' for line in guide)+'</section>')
    md.extend(['','## 哪些内容实际进入训练','',*sum(([line,''] for line in guide),[])])
    md+=['','## 从同一局追到最终训练任务','',decoded,block(ex,'text'),'第 139 局的三行来自第二次输入。第三次输出实际用于训练的候选 b 如下。',block(pretty(d['proposals']['b'])),'## 试训后再问 GPT','',split(rows[3])[0].splitlines()[-1],block(pretty({n:dict(outcomes=d['paired'][n]['outcomes']['all'],at8=d['paired'][n]['local']['at8']) for n in 'ab'})),'以上从 paired 中取出两项候选的全部对局结果和第 8 步任务数据。下方是完整的续训回答。',block(rows[3]['out'])]
    for i,((label,t,desc),row) in enumerate(zip(STEPS,rows,strict=True),1):
        before,data=split(row)
        md+=['',f'## {i}　{t}','',desc,'',links(row),'','### 输入中的任务指令摘录',block(before.splitlines()[-1],'text')]
        if i!=4:md+=['### 完整结构化输出',block(row['out'])]
        page+=[f'<section id="step{i}"><small>STEP 0{i}　 /　{row["usage"]["input_tokens"]:,} INPUT TOKENS</small><h2>{t}</h2><p>{desc}</p>']
        if i==2:page+=['<aside>'+decoded+'</aside>',section('输入片段 · 139 号对局，第 15 至 17 步',ex,True)]
        if i==4:page+=[section('输入片段 · 候选 b 的 128 局结果和接手后第 8 步的表现',pretty(dict(outcomes=d['paired']['b']['outcomes']['all'],at8=d['paired']['b']['local']['at8'])),True)]
        page+=[section('输入 · 本次任务指令末段',before.splitlines()[-1],True),section('输入 · 全部英文指令',before)]
        for name,value in data.items():
            page.append(section('输入数据 · '+name,pretty(value)))
        page += [section('输入原文 · 完整 prompt.txt',row['p']),section('输出格式约束 · schema.json',row['schema']),
                 '<div class="out">'+section('实际输出 · 完整 response.json',row['out'],True)+'</div></section>']
    page.append('</main></html>')
    (HERE/'S7400.html').write_text(''.join(page))
    (HERE/'S7400.md').write_text('\n'.join(md))
    (HERE/'export.json').write_text(pretty([{k:v for k,v in r.items() if k not in ('p','out','schema')} for r in rows])+'\n')
    for r in rows:
        for k in ('p','out','schema'):assert esc(r[k]) in (HERE/'S7400.html').read_text()

if __name__=='__main__':
    selected=[load(n) for n,_,_ in STEPS]
    viewer(selected)
    index=['# V14 每次已验收规划的输入与输出','','这里只列出各请求最终通过校验的那次调用。对照组和完整组均保留，按训练种子分组。forecast 为提前预定，adaptive 为看过实测反馈后选题。survey 调阅轨迹，draft 起草需求，demand 确定任务，continue 选择续训，deploy 提议部署，select 选择方案。每个目录名末尾是轮次。','','[先读 s7400 对照](S7400.md) · [可展开的全文](S7400.html)']
    counts=Counter()
    for s in range(7100,7900,100):
        index+=['',f'## s{s}','','| 调用 | 输入、输出和约束 | 输入 token |','|---|---|---:|']
        for f in sorted(ROOT.glob(f'*_s{s}_*/accepted.json')):
            q=load(f.parent.name)
            index.append(f'| `{q["label"]}` | {links(q)} | {q["usage"]["input_tokens"]:,} |')
            counts[s]+=1
    index.insert(2,f'本次导出包含 {sum(counts.values())} 次已验收请求。')
    (HERE/'ALL_CALLS.md').write_text('\n'.join(index)+'\n')
    for f in HERE.glob('*.md'):
        for ref in re.findall(r'\]\(([^)]+)\)',f.read_text()):assert (f.parent/ref).exists(),ref
    print(counts,(HERE/'S7400.html').stat().st_size)
