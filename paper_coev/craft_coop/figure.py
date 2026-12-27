from common import *
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
import numpy as np
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#1c3149','xtick.color':'#405369','ytick.color':'#405369','axes.unicode_minus':False,'pdf.fonttype':42})
teal='#00796d';orange='#c26624';navy='#183452'
fig,(a,b)=plt.subplots(1,2,figsize=(12.8,5.5),gridspec_kw={'width_ratios':[1.23,1]})
fig.subplots_adjust(left=.075,right=.966,bottom=.22,top=.727,wspace=.24)
fig.text(.026,.9,'Craftax-Coop    /    底层进步后，下一轮训练给谁？',weight='bold',size=20,color=navy)
fig.text(.026,.836,'石剑制作任务   ·   16 个独立团队   ·   每队 4,096 个留出开局   ·   每种主方法 102,400 个环境步',size=11,color='#576b82')
for ax in (a,b):
 ax.tick_params(length=0,pad=6)
 ax.grid(axis='y',color='#dee6ec',lw=.8);ax.set_axisbelow(True)
a.set_title('A    反馈组相对预定课程的完成率变化',loc='left',pad=12,fontsize=13,weight='bold')
r=list(csv.DictReader(open(OUT/'teams.csv',encoding='utf-8-sig')))
z=np.array([int(v['net'])*100/4096 for v in r])
x=np.arange(1,17)
a.axhline(0,color='#99a8b7',lw=1)
a.bar(x,z,color=[teal if v>0 else orange for v in z],width=.65)
a.scatter(x[z==0],z[z==0],s=17,color='#78899a')
a.set_xticks(x,[s['seed'][-2:]for s in r],fontsize=9)
a.set_yticks([-2,0,3,6,9,12],['−2','0','+3','+6','+9','+12'])
a.set_ylabel('百分点');a.set_xlabel('团队编号末两位',labelpad=7)
a.set_xlim(.35,16.65);a.set_ylim(-2.2,13)
a.axhline(z.mean(),ls='--',lw=1.4,c=navy)
a.text(.02,.9,'平均 +%.2f 个百分点'%z.mean(),transform=a.transAxes,color=navy,weight='bold',bbox=dict(fc='white',ec='none',pad=2))
a.text(.02,.79,'10 队提高，4 队持平，2 队下降',transform=a.transAxes,fontsize=10)
b.set_title('B    训练优先级反转  ·  团队 19112',loc='left',pad=12,fontsize=13,weight='bold')
q=next(v for v in csv.DictReader(open(OUT/'reversal.csv',encoding='utf-8-sig'))if v['seed']=='19112')
for role,col,lab in [('timber',orange,'专练采木'),('quarry',teal,'专练采石')]:
 y=[(int(q[stage+'_'+role])-int(q[stage+'_as_is']))*100/4096 for stage in ('base','joint')]
 b.plot([0,1],y,marker='o',color=col,lw=3,ms=8,label=lab)
 for i,u in enumerate(y):
  b.annotate(f'+{u:.2f}',(i,u),color=col,fontsize=11,xytext=(-8 if i==0 else 8,0),textcoords='offset points',ha='right' if i==0 else 'left',va='center',weight='bold')
b.set_xticks([0,1],['共同训练前','共同训练后'])
b.set_xlim(-.31,1.31);b.set_ylim(0,25);b.set_yticks(range(0,26,5));b.set_ylabel('专精带来的额外完成率（百分点）')
b.legend(loc='upper left',ncol=2,frameon=False,fontsize=10)
fig.text(.026,.04,'A 为预先指定的主比较。B 为事后角色替换实验，固定奖励与请求顺序，分别减去同一阶段未专精的成绩。',size=10,color='#526478')
for suf in ['pdf','png']:fig.savefig(OUT/('evidence.'+suf),dpi=150)
