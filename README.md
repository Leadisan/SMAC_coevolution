[BiCoSkill 交叉交换结果与证据](paper_coev/runs/p9_exchange/REPORT.md) · [2026-12-27 备份与复现说明](docs/BICOSKILL_20261227.md)

# RSI-STAR

SC2 三族微操、技能学习与上下层协同实验工作区。

## 目录与技能导航

- **[GLM 研究交接](docs/GLM研究交接.md)**：环境、技能、上下层反馈、独立结果和下一轮研究题。

- **[目录导航](docs/目录导航.md)**：文件夹用途、全部实验批次、历史报告分类。
- **[技能索引](docs/技能索引.md)**：基础技能、三族专项、源码、模型与历史版本。
- [三族完整技能清单](artifacts/cycle_20261122/三族5v5技能清单.md) · [三族周报](artifacts/cycle_20261122/三族5v5上下层协同训练周报_20261116-1122.md)。
- [11 月 24 日神族训练进展](artifacts/protoss95_20261124/神族95训练进展.md)。
- [本次清理记录](docs/清理记录_20261124.md)。

`artifacts/` 内也有冻结执行源码和模型，不能作为普通缓存整体删除。安装包已清理；重新执行安装脚本会重新下载。日常检查用下面的验证脚本。

## SC2LE 安装说明

本目录用于运行 Linux headless StarCraft II Learning Environment（SC2LE）：

- Blizzard StarCraft II Linux 4.10
- DeepMind PySC2 4.0.0
- Protobuf 3.20.3（与 PySC2 4.0 的生成代码兼容）
- googleapis-common-protos 1.57.0（保持 RPC 依赖与 Protobuf 3.20.3 一致）
- PySC2 mini-game maps
- Python 3.10 隔离环境：`.conda-py310/`

脚本设置了 `PYTHONNOUSERSITE=1`，不会依赖用户目录中的 Python 包。

## 当前状态

2026-11-03 已完成端到端 smoke：SC2 4.10 headless 进程成功启动，加载
`MoveToBeacon`，完成 `reset` 和一步 `no_op`，结果为 `status: PASS`。
最新输出见 `artifacts/smoke.log`。

2026-11-07 已把 `yszywj/SMAC_skills` 和官方 `oxwhirl/smacv2` 接入本目录，使用
独立 Python 3.10 环境完成真实 Protoss 5v5 配对 smoke：`nearest` 与
`adaptive-skill` 都完成了环境启动、合法观察、动作提交、终局、回放和清洁退出。
集成方式、方法边界及 CZ→SMAC 研究设计见 [SMAC_CZ_TRANSFER.md](SMAC_CZ_TRANSFER.md)。

## 安装与验证

```bash
cd /home/ubuntu/yunpan/RSI-STAR
./install_sc2le.sh
```

安装脚本会下载官方 SC2 Linux 包、mini-game 地图，安装 PySC2，并实际启动
`MoveToBeacon` 对局执行一步 no-op。成功标志为输出 JSON 中包含
`"status": "PASS"`，同时日志保存在 `artifacts/smoke.log`。

后续单独复测：

```bash
cd /home/ubuntu/yunpan/RSI-STAR
./run_smoke.sh
```

## SMACv2 Skill 环境

首次安装/核验（不会修改上面的 PySC2 smoke 环境）：

```bash
cd /home/ubuntu/yunpan/RSI-STAR
./install_smac_skills.sh
```

执行一局 `nearest` 和一局 `adaptive-skill` 的同场景真实配对 smoke：

```bash
cd /home/ubuntu/yunpan/RSI-STAR
./run_smac_smoke.sh
```

结果写入 `artifacts/smac_skills/smoke_<timestamp>_seed<seed>/`。脚本只把单局用于
安装闭环验证，不把胜率解释为性能比较。

在自己的程序中使用：

```bash
export SC2PATH=/home/ubuntu/yunpan/RSI-STAR/StarCraftII
/home/ubuntu/yunpan/RSI-STAR/.conda-py310/bin/python your_program.py
```

## License

Blizzard 官方下载页说明：SC2 Linux 包受 AI and Machine Learning License
约束；使用解压密码 `iagreetotheeula` 即表示接受该许可。PySC2 使用
Apache-2.0 License。

[2026-12-27 BiCoSkill 新增主实验、论文材料与复现入口](docs/BICOSKILL_20261227.md)
