"""Draw the predeclared contrast plus evidence for and against the hypothesized mechanism."""
from data2 import *
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy,teal,red,gray,gold,sea='#172f4a','#007969','#b54b2d','#617184','#985512','#4866b0'
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':navy,'xtick.color':gray,'ytick.color':gray,'axes.unicode_minus':False,'pdf.fonttype':42})
data=load(OUT/'scores.json')
u=data['panels']
d=data['contrasts']
rows=list(csv.DictReader((OUT/'teams.csv').open(encoding='utf-8-sig')))
fig=plt.figure(figsize=(13.7,7.4))
g=fig.add_gridspec(2,2,left=.074,right=.97,bottom=.135,top=.795,width_ratios=[1,1.23],height_ratios=[1,1],wspace=.37,hspace=.67)
a=fig.add_subplot(g[0,0])
b=fig.add_subplot(g[1,0])
c=fig.add_subplot(g[:,1])
fig.text(.037,.92,'Craftax-Coop   /   全员持续学习后，逐轮看反馈能额外提高完成率吗？',weight='bold',fontsize=19)
fig.text(.039,.858,'三人石剑任务     ·     16 个独立训练团队     ·     4,096 个配对留出开局     ·     各组每队 102,400 个训练环境步',color=gray)
for ax in [a,b,c]:
    ax.tick_params(length=0,pad=5)
    ax.grid(axis='y' if ax!=c else 'x',color='#dfe7ed',lw=.8)
    ax.set_axisbelow(True)
a.set_title('A     全队制剑完成率（%）',loc='left',weight='bold',fontsize=12,pad=11)
for arm,name,color,style in [('open','预定课程',gold,'--'),('ppo','全员 PPO',sea,':'),('stats','统计选题',gray,'-.'),('full','连续反馈',teal,'-')]:
    a.plot(range(5),[u[k]['rate'] for k in ['base']+[arm+str(i)for i in range(1,5)]],marker='o',ms=4,lw=2,color=color,ls=style,label=name)
a.legend(fontsize=9,frameon=False,ncol=2,loc='lower right',columnspacing=.7)
a.set_xticks(range(5),['基座','第 1 轮','第 2 轮','第 3 轮','第 4 轮'])
a.set_yticks([0,20,40,60,80])
a.set_ylim(0,88)
b.set_title('B     逐队差值（连续反馈减预定，百分点）',loc='left',weight='bold',fontsize=12,pad=11)
delta=np.array([int(x['net'])/40.96 for x in rows])
b.axhline(0,color=gray,lw=.7)
b.bar(range(16),delta,color=[teal if z>0 else red for z in delta],width=.68)
b.set_xticks(range(16),[x['seed'][-2:] for x in rows],fontsize=9)
c.set_title('C     对照差值与双向重采样 95% 区间（百分点）',loc='left',weight='bold',fontsize=12,pad=11)
pairs=[('full4-open4','连续反馈 − 预定'),('mean234','第 2–4 轮均值差'),('full4-late4','连续反馈 − 末轮'),('full4-ppo4','连续反馈 − PPO'),('full4-stats4','连续反馈 − 统计'),('full4-router4','连续反馈 − 调度'),('route4-open4','仅换练习战术'),('need4-open4','仅换能力需求'),('training_interaction','战术与需求交互'),('proposal_mean','同权重即时战术差')]
c.axvline(0,color=gray,lw=1.1)
c.set_yticks(range(len(pairs)),[name for k,name in pairs])
c.set_ylim(len(pairs)-.45,-.55)
lo=min(0,min(d[k]['ci'][0] for k,_ in pairs));hi=max(0,max(d[k]['ci'][1] for k,_ in pairs))
span=max(.1,hi-lo)
c.set_xlim(lo-span*.11,hi+span*.29)
for i,(k,label) in enumerate(pairs):
    r=d[k]
    m=r['delta'];lb,ub=r['ci']
    col=teal if lb>0 else (red if ub<0 else gray)
    if i==0:c.axhspan(-.46,.46,color='#eef7f5',zorder=-1)
    if i in [1,5,8]:c.axhline(i+.5,color='#d4dfe8',lw=.8)
    c.plot([lb,ub],[i,i],lw=2,color=col)
    c.scatter([m],[i],color=col,s=40,zorder=4)
    c.text(hi+.27*span,i,f'{m:+.2f}',color=col,ha='right',va='center',weight='bold',fontsize=10)
fig.text(.039,.039,'预先指定的主要比较为第 4 轮连续反馈与预定课程之差。其余为辅助比较。即时战术在同一组训练前权重上回放，取第 2–4 轮均值。',fontsize=10,color=gray)
for ext in ['png','pdf']:fig.savefig(OUT/('evidence.'+ext),dpi=160)
