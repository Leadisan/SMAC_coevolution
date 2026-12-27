"""Plot paired route reversals and decision frequencies. No selection or retraining."""
from data2 import *
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy,teal,red,gray,gold,sea='#172f4a','#007969','#b54b2d','#617184','#985512','#4866b0'
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':navy,'xtick.color':gray,'ytick.color':gray,'axes.unicode_minus':False,'pdf.fonttype':42})
rows=list(csv.DictReader((OUT/'cells.csv').open(encoding='utf-8-sig')))
fig,(a,b)=plt.subplots(1,2,figsize=(13.6,6.2),gridspec_kw={'width_ratios':[1.25,1]})
fig.subplots_adjust(left=.172,right=.968,bottom=.227,top=.739,wspace=.255)
fig.text(.025,.905,'协作关系怎样变化？    同一批开局中，战士自采的价值会反转',weight='bold',fontsize=19)
fig.text(.026,.839,'左图使用留出开局和固定战术。右图统计 GPT 为下一轮安排的练习分工。两图中第 n 轮分别表示训练后与训练前。',color=gray,fontsize=10.5)
a.set_title('A     自采相对远程的完成率差（百分点）',loc='left',weight='bold',fontsize=12,pad=15)
z=np.array([[float(q[f'round{j}_local_delta'])for j in range(1,5)]for q in rows])
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
cmap=LinearSegmentedColormap.from_list('divergent',[red,'#f7f8f9',teal])
a.imshow(z,norm=TwoSlopeNorm(0,-23,46),aspect='auto',interpolation='none',cmap=cmap)
for i in range(8):
    for j in range(4):
        v=z[i,j]
        a.text(j,i,f'{v:+.1f}',fontsize=11,ha='center',va='center',color='white' if v<-11 or v>24 else navy,weight='bold'if i==6 else 'normal')
a.set_yticks(range(8),[f"{i}    {'绕路' if i>=4 else '近树'}    取木{'难' if i&2 else '易'}    采石{'难' if i&1 else '易'}"for i in range(8)],fontsize=10)
a.set_xticks(range(4),[f'第 {i} 轮后'for i in range(1,5)])
a.get_yticklabels()[6].set_weight('bold')
a.get_yticklabels()[6].set_color(navy)
a.add_patch(plt.Rectangle((-.49,5.51),3.98,.98,fill=False,ec=navy,lw=1.7))
a.tick_params(length=0,pad=6)
b.set_title('B     类别 6 计划让战士尝试自采的团队数',loc='left',fontsize=12,weight='bold',pad=15)
b.set_axisbelow(True)
b.grid(axis='y',color='#dfe7ed',lw=.8)
b.tick_params(length=0,pad=5)
x=np.arange(3)
for arm,name,offset,color in [('open','预定课程',-.18,gold),('full','连续反馈',.18,teal)]:
    n=[sum(load(root(s)/'plans'/f'{arm}{i}.json')['routes'][6][0] in 'lr'for s in SEEDS)for i in [2,3,4]]
    b.bar(x+offset,n,.32,label=name,color=color)
    for t,v in zip(x,n):b.text(t+offset,v+.37,str(v),ha='center',va='bottom',color=color,weight='bold')
b.legend(frameon=False,ncol=2,loc='upper center',fontsize=10)
b.set_xticks(x,[f'第 {i} 轮前'for i in [2,3,4]])
b.set_yticks([0,4,8,12,16])
b.set_ylim(0,17)
fig.text(.026,.113,'自采方案 l10 先求石并持续自采，远程方案 s10 先求石再求木。正值表示自采占优。类别 6 包含 560 个开局和 16 个独立训练团队。',color=gray,fontsize=10)
fig.text(.026,.064,'右图包含自采和并行采集两种提议，未按练习混合比例加权。预定组也能提前切换战术。战术改变本身不能证明连续反馈提高最终完成率。',color=gray,fontsize=10)
for ext in ['png','pdf']:fig.savefig(OUT/('mechanism.'+ext),dpi=150)
