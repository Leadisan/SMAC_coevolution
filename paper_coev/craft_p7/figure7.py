"""Manuscript panel from the two prespecified P7 scores. No pooling."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
  'axes.spines.bottom':False,'xtick.color':'#526477','ytick.color':'#526477','font.size':11,'axes.unicode_minus':False})
ink='#18334C';sub='#536579';grid='#E2E9F0';green='#00796F';blue='#2961AC';purple='#7453AB';clay='#B74A2E';silver='#9CADBF'
run=Path(__file__).resolve().parents[1]/'runs'
Y=run/'craft_coop_p7';Z=run/'smac_p7'
c=json.loads((Y/'outcomes.json').read_text());s=json.loads((Z/'outcomes.json').read_text())
fig=plt.figure(figsize=(13.8,9.1),facecolor='white')
def title(x,y,t,sz,colour=ink,weight=True):
    fig.text(x,y,t,fontproperties=bold if weight else font,fontsize=sz,color=colour)
title(.04,.946,'BiCoSkill   /   战术重组与新技能需求的独立贡献',21)
title(.04,.901,'全员持续训练。GPT 各组共享首轮技能库，后两轮分别启用战术重组 T 和新技能需求 D。两项任务单独估计。',12,sub,False)
def arm(a):return ('f' if a.isdigit() else '')+a+'3'
names=['00','10','01','11','open','ppo']
labels=['首轮库','仅 T','仅 D','T + D','无新反馈','全员 PPO']
colors=[silver,blue,purple,green,'#7D889F','#637A8E']
effects=['vs00','vs10','vs01','vsOpen','vsPPO','interaction']
rows=['两项更新合计','给 T 加 D','给 D 加 T','加入中间反馈','相对全员 PPO','交互项']
for i,(a,b,cmp,task) in enumerate([(c['id'],c['ood'],c['primary'],'A     Craftax-Coop     /     制剑成功率'),(s['id']['totals'],s['ood']['totals'],s['id']['primary'],'B     SMACv2     /     整局胜率')]):
    off=.04+.495*i
    title(off,.837,task,15)
    ax=fig.add_axes([off+.022,.585,.389,.213])
    vals=[[side[arm(k)if not i else k]['pct']for k in names]for side in [a,b]]
    xpos=np.arange(6,dtype=float)
    ax.bar(xpos,vals[0],color=colors,width=.64)
    ax.scatter(xpos,vals[1],s=40,facecolor='white',edgecolor=ink,lw=1.5,zorder=4)
    for x,y in enumerate(vals[0]):
        ax.text(x,max(y,vals[1][x])+3.3,f'{y:.1f}',fontsize=11,color=ink,ha='center',weight='bold')
    ax.set_ylim(0,107);ax.set_yticks([0,25,50,75,100],labels=['0','25','50','75','100%'])
    ax.grid(axis='y',color=grid);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
    ax.set_xticks(xpos,labels,fontproperties=font)
    title(off,.488,'主面板的配对差值与校正区间（百分点）',13)
    y=np.arange(6)[::-1]
    ax=fig.add_axes([off+.105,.146,.252,.302])
    extent=max(abs(edge)for key in effects for edge in cmp[key]['adjusted'])
    step=next(j for j in [1,2,3,5,10,15,20,25,35,50,60,75,100] if j*2>=extent)
    ax.set_xlim(-step*2.1,step*2.1)
    ax.set_xticks(np.arange(-2,3)*step);ax.set_yticks(y,rows,fontproperties=font)
    ax.tick_params(length=0,pad=7);ax.grid(axis='x',color=grid);ax.set_axisbelow(True)
    ax.axvline(0,c=silver,lw=1.5)
    ax.set_ylim(-.5,5.5)
    for z,key in zip(y,effects):
        u=cmp[key];lo,hi=u['adjusted'];m=u['pp']
        col=green if lo>0 else (clay if hi<0 else sub)
        ax.plot([lo,hi],[z,z],lw=2.6,color=col,solid_capstyle='round')
        ax.scatter(m,z,s=56,color=col,ec='white',zorder=3)
        ax.text(1.04,z,f'{m:+.2f}',transform=ax.get_yaxis_transform(),ha='left',va='center',color=col,weight='bold',size=11)
title(.04,.064,'柱和数字为主面板，○ 为能力偏移或阵容迁移。交互项为 11 − 10 − 01 + 00。绿色和橙色的区间分别落在零点右侧和左侧。',11,sub,False)
title(.04,.029,'训练种子与共享开局双向配对重采样 20,000 次，每个环境的六项比较分别控制族错误率 5%。SMACv2 区间以三个历史起点为条件。',11,sub,False)
for ext in ['pdf','png']:fig.savefig(Y/('results.'+ext),dpi=145)
