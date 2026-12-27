"""Build the main-panel comparison from sealed outcomes. No sample filtering."""
from contract import W, read, np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MultipleLocator
def fp(sz,bold=False):
    font='Bold'if bold else 'Regular'
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+font+'.ttc',size=sz)
ink='#142d40';sub='#51687a';grid='#d5dee6'
palette=['#12699F','#00816C']
keys=['feedback','addD','addT','vs00','vsPPO','interaction']
names=['中途反馈   11 − open','新增技能   11 − 10','战术重组   11 − 01','持续更新   11 − 00','全员基线   11 − PPO','交互项   11 − 10 − 01 + 00']
arms=['11','open','01','10','00','ppo']
labels=['完整组','只看起点','仅新增技能','仅重组战术','首轮技能库','全员 PPO']
fig=plt.figure(figsize=(13.9,7.8),facecolor='white')
def txt(x,y,s,size=12,color=ink,b=False,align='left'):
    fig.text(x,y,s,fontproperties=fp(size,b),color=color,ha=align,va='center')
txt(.043,.937,'BiCoSkill   /   第九轮配对盲测',21,ink,True)
txt(.043,.871,'三轮全员 PPO    ·    每条活跃规划路径 3 次决策    ·    同一环境内训练和诊断步数相等',12,sub)
txt(.043,.771,'整局成功率',14,ink,True)
txt(.535,.771,'完整组的配对增益',14,ink,True)
txt(.698,.771,'百分点    /    线段为六项校正区间',11,sub)
left=fig.add_axes([.147,.245,.286,.459])
right=fig.add_axes([.619,.245,.294,.459])
vals=[]
for i,(dom,name,top) in enumerate([('smac','SMACv2  ·  18 个微调种子 × 80 个开局',.24),('craft','Craftax-Coop  ·  12 个种子 × 2,048 个布局',.54)]):
    d=read(W/dom/'outcomes.json')['id'];color=palette[i]
    txt(top,.816,'●  '+name,11,color,True)
    y=np.arange(5,-1,-1)+.167*(1-2*i)
    pct=[d['totals'][k]['pct'] for k in arms]
    left.barh(y,pct,height=.246,color=color,zorder=3)
    for yi,p in zip(y,pct):left.text(p+1.6,yi,f'{p:.1f}%',fontproperties=fp(10),color=color,va='center')
    for j,k in enumerate(keys):
        z=d['primary'][k];lo,hi=z['adjusted'];p=z['pp']
        vals.extend([lo,hi])
        right.plot([lo,hi],[y[j],y[j]],color=color,lw=2.1,zorder=3,solid_capstyle='round')
        right.scatter([p],[y[j]],color=color,s=48,edgecolors='white',lw=.9,zorder=4)
        right.text(1.04,y[j],f'{p:+.2f}',fontproperties=fp(10,True),color=color,va='center',transform=right.get_yaxis_transform())
left.set_xlim(0,111);left.set_xticks([0,25,50,75,100])
right.set_xlim(10*np.floor((min(vals)-1)/10),10*np.ceil((max(vals)+1)/10));right.xaxis.set_major_locator(MultipleLocator(10))
right.axvline(0,color='#758ca1',lw=1.2)
for a,words in [(left,labels),(right,names)]:
    a.set_ylim(-.55,5.55);a.set_yticks(np.arange(5,-1,-1),words,fontproperties=fp(11),color=ink)
    a.tick_params(axis='both',length=0,pad=8)
    a.tick_params(axis='x',labelsize=10,colors=sub)
    for sp in a.spines.values():sp.set_visible(False)
    a.grid(axis='x',color=grid,lw=.75,ls=':',zorder=0)
    for yy in [0.5,1.5,2.5,3.5,4.5]:a.axhline(yy,color='#e9eef2',lw=.75,zorder=0)
txt(.043,.137,'11 同时更新战术和技能，10 只重组战术，01 只新增技能，00 保留首轮技能继续训练。open 同时更新两项，仅接收起点测量。',10.8,ink)
txt(.043,.081,'每个环境内对训练种子和共同开局分层配对重采样 20,000 次。SMACv2 使用三个历史起点，每个起点六次微调。图中只含主测试。',10.4,sub)
for ext in ['png','pdf']:
    fig.savefig(W/('results.'+ext),dpi=152,facecolor='white')
