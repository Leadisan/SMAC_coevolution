# Craft P5–P7 逐局备份

本目录由原始 held 下的 index.json 与动作轨迹提取。逐条验证源 NPZ 哈希、战士动作 9 和终态成功字段、原记录胜数。按索引记录保留数组，多条记录可以引用同一份物理轨迹，不能直接合计为独立样本。每项保留原 NPZ 哈希、初始状态哈希、胜数和面板长度。提供逐开局配对分析，省去每条完整动作流和逐帧张量。

在仓库内运行 python3 paper_coev/reviews/20261227_recovery/compact.py 复查矩阵，--pack 仅用于拥有原始轨迹文件的服务器重新生成。需要 NumPy。读出指定逐局结果的方法如下。

    from pathlib import Path
    import json, numpy as np
    root = Path('paper_coev/reviews/20261227_recovery')
    key = '25101/id/full3'
    rec = json.loads((root/'p5.json').read_text())['traces'][key]
    with np.load(root/'p5.npz') as z:
        outcomes = np.unpackbits(z[key])[:rec['n']]
    assert outcomes.sum() == rec['wins']
