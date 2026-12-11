"""Reduce the controlled development fork table to a small provenance-checked model input."""
from prior import HERE, read, write
table=read(HERE/'controlled.json')
indices=[(3,26),(8,17),(3,22),(1,37),(6,16)]
cases=[]
for scene,step in indices:
    c=next(c for c in table['cases'] if (c['scene'],c['step'])==(scene,step))
    examples=[[o['a'],o['projected'],o['distance'],o['actual'],o['recovered'],o['hp4'],o['win']] for o in c['options']]
    cases.append(dict(scene=scene,step=step,owner=c['owner'],target=c['target'],standing=c['standing'],hp0=c['hp0'],branches=examples))
write(HERE/'brief_controlled.json',dict(split='旧开发8局中5局有锚点，另无任何最终局',method='11同前缀机会，37单次走位或停步原生分支；之后同一控制器。D3t26为事先选定的正例。四拍血盾/存活跨越技能结束追踪同一单位。距离是当前可见目标静止预测，不保证进入下次可攻。',counts=table['counts'],fields=['方向(1停步)','预计覆盖','预计终点到原目标距离','实际覆盖','同技能内原目标攻击且冷却重置','固定四拍末血盾占比','终局胜'],cases=cases))
