"""Figures generated exclusively from the locked analysis outputs."""
from common4 import *
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy,teal,red,gray,gold,blue='#172f4a','#007968','#b44828','#556980','#9a581c','#4162ab'
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':navy,'xtick.color':gray,'ytick.color':gray,'axes.unicode_minus':False,'pdf.fonttype':42})
from matplotlib.patches import FancyArrowPatch,Rectangle
def trace(ax,fp,color,label):
    with np.load(W/fp)as r:
        a=r['actions'][:,2,2]
        f=r['states'][:,2]
    y,x=(f[0,6:8]-f[:,6:8]).T
    assert f[0,38]==1 and f[0,6]==-3 and f[0,7]==0
    ax.set_aspect('equal')
    ax.set_xlim(-1.55,1.55);ax.set_ylim(1.55,-3.55)
    ax.set_xticks([]);ax.set_yticks([])
    ax.set_title(label,color=color,pad=15,fontweight='bold',fontsize=13)
    for i in range(-1,2):
        for j in range(-3,2):
            ax.add_patch(Rectangle((i-.48,j-.48),.96,.96,color='#f0f5f8'))
    for i,j,name,c in [(0,-1,'墙',gray),(0,-3,'铁矿',navy),(0,0,'起点',color),(-1,1,'工作台',blue)]:
        ax.add_patch(Rectangle((i-.45,j-.45),.9,.9,color=c))
        ax.text(i,j,name,ha='center',va='center',color='white',fontsize=10)
    assert f[0,42]==1 and f[0,43]==-1
    for t in range(6,14 if f[-1,22] else 8):
        if (y[t],x[t])==(y[t+1],x[t+1]):continue
        o=0 if f[-1,22] else (-.21 if t==6 else .21)
        ax.add_patch(FancyArrowPatch((x[t],y[t]+o),(x[t+1],y[t+1]+o),arrowstyle='-|>',shrinkA=26 if x[t]==0 else 3,
                   shrinkB=26 if x[t+1]==0 and y[t+1]==0 else 3,mutation_scale=16,color=color,lw=2))
    if f[-1,22]:
        ax.annotate('',(0,-3),(-1,-3),arrowprops=dict(arrowstyle='->',color=color,lw=1.8,ls='dashed',shrinkB=24))
        ax.set_xlabel('第 14 步采铁，第 16 步成剑',color=color,fontsize=10,labelpad=10)
    else:
        ax.text(-1,-.48,'往返 4 次',color=color,ha='center',fontsize=10)
        ax.set_xlabel('第 18 步仍未采铁',color=color,fontsize=10,labelpad=10)
fig,ax=plt.subplots(1,3,figsize=(11.8,4.35),gridspec_kw={'width_ratios':[1,1,1.55]})
fig.subplots_adjust(wspace=.3)
trace(ax[0],'held/24106/id/full4.npz',red,'启用矿工对齐')
trace(ax[1],'additional/24106/drop14.npz',teal,'只停用矿工对齐')
a=ax[2]
data=load(W/'additional/24106/result.json')['summary']
a.set_title('整组末轮新技能的边际贡献',pad=15,fontweight='bold',fontsize=13)
for lbl,p,q,c in [('旧触发条件','neither','only_new',teal),('更新触发条件','only_gates','both',red)]:
    values=[data[p],data[q]]
    a.plot([0,1],values,marker='o',lw=2.6,color=c,ms=7)
    for x,y in enumerate(values):
        a.text(x,y+(6 if y>1830 else -10),str(y),color=c,ha='center',fontweight='bold')
    a.text(.61,(values[0]+values[1])/2+(30 if c==red else -22),lbl+f'  {values[1]-values[0]:+d} 局',color=c,ha='center',fontsize=10)
a.set_xlim(-.15,1.15);a.set_ylim(1780,1920)
a.set_xticks([0,1],['停用全部新增','启用全部新增'])
a.set_ylabel('成功局数（共 2,048 局）',color=gray)
a.set_axisbelow(True)
a.grid(axis='y',color='#e2e9ee')
a.tick_params(length=0,pad=7)
for ext in ['png','pdf']:fig.savefig(W/('mechanism.'+ext),bbox_inches='tight',dpi=160)
