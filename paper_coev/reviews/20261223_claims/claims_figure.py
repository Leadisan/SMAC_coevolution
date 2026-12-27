"""Describe logged finite contrasts. No fitting or model selection."""
from pathlib import Path
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
D=Path(__file__).resolve().parent
runs=D.parents[1]/'runs'
p1=json.loads((runs/'craft_coop_p1/reversal.json').read_text())
p4=json.loads((runs/'craft_coop_p4/scores.json').read_text())
extra=json.loads((D/'secondary.json').read_text())
ink,navy,teal,rust,gray='#142d49','#245597','#007565','#b34022','#52677e'
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':ink,'xtick.color':gray,'ytick.color':gray,'axes.unicode_minus':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(14.7,4.0),gridspec_kw={'width_ratios':[1,1,1.5]})
fig.subplots_adjust(wspace=.38,top=.76,bottom=.16)
def heading(a,title,note):
    a.text(0,1.23,title,transform=a.transAxes,weight='bold',fontsize=14)
    a.text(0,1.08,note,transform=a.transAxes,color=gray,fontsize=10)
    a.tick_params(length=0,pad=6)
    a.set_axisbelow(True)
def line(a,v,x,unit,pad,ymin,ymax):
    a.grid(axis='y',color='#dfe8ef')
    a.axhline(0,color=gray,linewidth=1)
    a.plot([0,1],v,color='#8a9caa',lw=2.3)
    for i,y in enumerate(v):
        c=teal if y>0 else rust
        a.scatter(i,y,s=76,color=c,zorder=4)
        a.text(i,y+(pad if y>0 else -pad),unit.format(y),va='center',ha='center',fontweight='bold',color=c)
    a.set_xlim(-.31,1.31);a.set_ylim(ymin,ymax);a.set_xticks([0,1],x)
heading(axs[0],'A   训练选择的价值会变','P1  ·  反馈选人减预定选人，百分点')
line(axs[0],[p1['old_fixed_plan_role']['delta_pp'],p1['fixed_plan_role']['delta_pp']],['共同训练前','共同训练后'],'{:+.2f}',.78,-5.1,5.1)
heading(axs[1],'B   调度改变新技能的贡献','P4  ·  24114 队，矿石对齐开减关，局')
v=next(r[2:]for r in extra['strict_sign_flip']if int(r[0])==24114)
line(axs[1],v,['原触发条件','更新触发条件'],'{:+d}',19,-45,191)
a=axs[2]
heading(a,'C   提前获得反馈能多赢多少？','P4  ·  连续反馈减对照，百分点，八项比较共同校正')
a.grid(axis='x',color='#dfe8ef')
a.axvline(0,color=gray,lw=1.25)
for i,(panel,control)in enumerate([('id','open'),('id','late'),('ood','open'),('ood','late')]):
    q=p4[panel]['contrasts'][control]
    lo,hi=q['adjusted']
    c=teal if lo>0 else gray
    a.plot([lo,hi],[i,i],lw=2,color=c)
    a.scatter(q['pp'],i,color=c,s=61,zorder=3)
    a.text(hi+.23,i,f"{q['pp']:+.2f}",color=c,va='center',fontweight='bold')
a.set_yticks(range(4),['原配置 · 预定','原配置 · 末轮','未见配置 · 预定','未见配置 · 末轮'])
a.set_xlim(-4.5,6.3);a.set_xticks([-4,-2,0,2,4]);a.set_ylim(3.5,-.5)
fig.text(.018,-.04,'A、B 为事后干预。A 汇总 16 队的训练分支。B 为 38 个新增技能中的一个个案。C 是预设主比较的一部分，横线为校正区间。',fontsize=10,color=gray)
for ext in ['png','pdf']:fig.savefig(D/('claims.'+ext),bbox_inches='tight',dpi=165)
