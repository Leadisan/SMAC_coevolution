# BiCoSkill P9 | 统一反馈实验

[事前方案](../runs/bicoskill_p9/PROTOCOL.md) · [第八轮 SMACv2 独立复核](../reviews/20261224_p8_smac/REPORT.md) · [共同算法](contract.py) · [反馈与请求](plan.py) · [审计](seal.py) · [盲测复算](score.py) · [成本复核](ledger9.py)

所有命令从 RSI-STAR 根目录执行。实验目录固定为 `paper_coev/runs/bicoskill_p9`。请在新副本中另开实验，保留此处的权重、调用回执和封存文件。SMAC 复用了第八轮的部分源代码，少量类名、注释仍写着 P8 和 8 种子。实际种子以 `contract.SEEDS9` 和调用记录为准。

## 实验单位

* 同一个训练种子下，各组复用相同起点和本轮随机数设置。SMACv2 每个起点有 6 次独立微调，计 3 个历史起点、18 个微调种子。Craftax-Coop 是基于 Craftax 的三人协作制剑任务，有 12 次从初始化开始的训练。这里没有把重复使用的开局或同源微调当作全新的预训练。
* 阶段一，除 PPO 之外各组同用一次 GPT 提案、一个 PPO 更新阶段和一份探测。阶段二，将同一个提案拆成 T、D，分别部署在 10、01、11 三组中，00 仅继续训练。阶段三，各分支依据自己的历史更新。open 每次只看起点测量、已有技能定义和部署文本。三个阶段都保留全员学习。
* T 改变旧技能的执行条件、贡献倍率以及有界动作偏好。D 添加条件、动作特征和训练奖励。每项技能的局部完成条件仅供诊断。新列系数为零时不能直接改变策略，后续从 PPO 更新中学习。两环境共用协议和消融，任务、奖励量纲、基础网络和原生步长各自保留。
* 每种子只采样 7 份 GPT 提案。对应 init1、joint2、open2、113、103、013、open3。末阶段生成方案时仍使用统一的完整输出格式，10/01 在执行时仅启用相应部分。00 只用第一份提案，PPO 不用 GPT。每个活跃 GPT 路径消耗 3 份提案。共享的提案和训练节点只计一次物理开销。没有把令牌总数强制填齐。
* dev 探测只额外关闭当前最常改变合法贪心选择的一项技能。某项在已到达状态下改变过动作、得到了梯度、关闭后引起变化，三者含义不同。没有一次测试替代全部技能的边际价值判定。无技能时按相同预算额外采样。末轮 noT、noD、neither 是同一完整组权重的部署干预，无法消除训练期间已有影响。

## 检查现有实验

```bash
source paper_coev/p9/env.sh smac
for f in "$W"/*.sha256; do sha256sum -c --quiet "$f"; done
"$Q" -Bu "$V/smac/test_p9.py"
for d in smac craft; do
    "$Q" -Bu "$V/seal.py" "$d" partial
    ls "$W/$d/logs"
done
```

盲测退出成功后，在保留原始文件的副本里用下列命令重新计算同名汇总。评分从逐局记录读取，预算复核从训练账本和终局动作重新计数。均无需调用 GPT 或模拟器。

```bash
source paper_coev/p9/env.sh smac
for d in smac craft; do
    "$Q" -Bu "$V/score.py" "$d"
    "$Q" -Bu "$V/ledger9.py" "$d"
done
```

每个环境的 `<种子>/calls/<节点>/try_0/prompt.txt` 和 `response.json` 是原始输入输出，成功的尝试号见同级上层的 `accepted.json`，执行方案在 `<种子>/plans`。命令行指定模型和推理档位，具体以后端回执的实际字段为准。封存时逐个重建提示词、检查哈希与父节点依赖。脚本 `base.sh` 对应公共起点，`ask.sh` 对应计划任务，`launch.sh <smac|craft> train` 对应训练，`finish.sh <smac|craft>` 等待各自的退出标记，封存后盲测和评分。9 条 SMACv2 通道各有 8 个环境，4 条 Craftax 通道在 GPU 上批处理。运行中禁止重新启动同一任务。

## 读表

- `summary.csv` 包含各组胜数、局数和环境步。`paired.npz` 的行按种子递增，列为共同开局。`episodes.csv` 是 SMACv2 逐局摘要，`events.csv` 是 Craftax 每种子事件计数。
- `contrasts.csv` 中 ID 的六个 primary 读 bonf_low / bonf_high。区间生成同时重采样训练种子和共同开局，在起点与场景内分层，保留同一抽样中各组配对。普通区间、部署关闭、迁移、分层行为均为辅助分析。
- `programs.csv` 中 exposed 指新增技能在训练中区分过合法动作，updated 指至少一列权重有变化。第三阶段没有开发评估，complete 为 0 时 wins 没有胜率含义。`costs.json` 计模型调用及令牌，`ledger.json` 加入预训练、失败重算、诊断、留出局和物理总步数。
- Craftax 初次诊断误用后继状态核验上一动作，中断 4 批。原始日志、旧版本、权重位于 `craft/logs/pre_fix`。修复只改变诊断所用观测与掩码。复核比较所有模型和优化器数组，并按首次动作后的非法性推回每批 1,024 个诊断步。两次训练的开销都计入物理成本，只采用一条有效训练路径。
