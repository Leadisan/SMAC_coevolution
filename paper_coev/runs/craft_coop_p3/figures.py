"""Figures generated exclusively from the locked analysis outputs."""
from common3 import *
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy,teal,red,gray,gold,blue='#172f4a','#007968','#b44828','#556980','#9a581c','#4162ab'
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':navy,'xtick.color':gray,'ytick.color':gray,'axes.unicode_minus':False,'pdf.fonttype':42})
scores=load(W/'scores.json')
cr=scores['contrasts']
rates=scores['rates']
teams=list(csv.DictReader((W/'teams.csv').open(encoding='utf-8-sig')))
def plot_effects(ax,pairs,n=0):
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8)
    ax.grid(axis='x',color='#dfe7ed',lw=.7)
    ax.axvline(0,color=gray,lw=1.1)
    ax.set_yticks(range(len(pairs)),[v for k,v in pairs])
    ax.set_ylim(len(pairs)-.55,-.55)
    bounds=np.array([cr[k]['simultaneous' if i<n else 'ci95']for i,(k,v)in enumerate(pairs)])
    hi=max(0,bounds.max());lo=min(0,bounds.min());span=max(.05,hi-lo)
    ax.set_xlim(lo-.06*span,hi+.34*span)
    for i,(k,label)in enumerate(pairs):
        avg=cr[k]['pp']
        left,right=bounds[i]
        col=teal if left>0 else (red if right<0 else gray)
        if i<n:ax.axhspan(i-.46,i+.46,color='#eff6f5',zorder=-2)
        if i==n and n>0:ax.axhline(i-.5,color='#d4dfe8',lw=1)
        ax.plot([left,right],[i,i],lw=2,color=col)
        ax.scatter([avg],[i],color=col,s=36,zorder=3)
        ax.text(hi+.32*span,i,f'{avg:+.2f}',ha='right',va='center',weight='bold',color=col)
def draw():
    fig=plt.figure(figsize=(14,7.6))
    g=fig.add_gridspec(2,2,left=.07,right=.977,bottom=.14,top=.80,wspace=.52,hspace=.7,width_ratios=[1,1.1])
    a=fig.add_subplot(g[0,0]);b=fig.add_subplot(g[1,0]);c=fig.add_subplot(g[:,1])
    fig.text(.035,.92,'Craftax-Coop P3    /    按轨迹生成新技能，能否提高同预算完成率？',weight='bold',fontsize=19)
    fig.text(.036,.859,'三人石剑任务    ·    16 个训练团队    ·    4,096 个配对留出开局    ·    每组每队 163,840 个训练环境步',color=gray)
    for ax in [a,b]:
        ax.tick_params(length=0,pad=6);ax.grid(axis='y',color='#dfe7ed',lw=.7);ax.set_axisbelow(True)
    a.set_title('A    留出完成率（%）',loc='left',fontsize=13,weight='bold',pad=12)
    for arm,label,color,style in [('ppo','全员 PPO',blue,'--'),('stats','统计规则',gray,':'),('open','预定课程',gold,'-.'),('full','连续反馈',teal,'-')]:
        line=[rates['base']]+[rates[arm+str(i)]for i in range(1,5)]
        a.plot(range(5),line,ls=style,color=color,label=label,marker='o',ms=4,lw=2)
    a.set_xticks(range(5),['基座','第 1 轮','第 2 轮','第 3 轮','第 4 轮'])
    a.set_ylim(0,100);a.set_yticks(range(0,101,20))
    a.legend(fontsize=9,frameon=False,ncol=2,loc='lower right',columnspacing=.8)
    b.set_title('B    连续反馈减预定课程（逐队，百分点）',loc='left',fontsize=13,weight='bold',pad=11)
    z=np.array([float(t['net'])/40.96 for t in teams])
    b.axhline(0,color=gray,lw=.7)
    b.bar(range(16),z,color=[teal if v>0 else red for v in z],width=.68)
    b.set_xticks(range(16),[t['seed'][-2:]for t in teams],fontsize=9)
    c.set_title('C    连续反馈减各组（百分点）',loc='left',fontsize=13,weight='bold',pad=11)
    pairs=[('full4-'+k+'4',label)for k,label in [('open','GPT 预定课程'),('ppo','全员 PPO'),('stats','统计规则'),('stats0','统计规则无加奖'),('late','只在末轮反馈'),('yoked','使用其他队的方案'),('first','只沿用第一轮'),('features','仅动作特征'),('pay','仅额外奖励')]]
    plot_effects(c,pairs,3)
    fig.text(.036,.042,'浅色底纹为预先规定的三项主比较，区间按三项比较作 Bonferroni 校正。其余为辅助比较，显示 95% 区间。按训练团队和开局两个维度重采样。',color=gray,fontsize=10)
    for ext in ['png','pdf']:fig.savefig(W/('evidence.'+ext),dpi=145)
if __name__=='__main__':draw()
