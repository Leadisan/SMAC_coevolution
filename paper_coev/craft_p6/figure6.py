from common4 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
  'axes.spines.bottom':False,'xtick.color':'#516278','ytick.color':'#516278','font.size':11,'axes.unicode_minus':False})
ink='#182F4C';sub='#4A6380';grid='#E1E9F0';green='#03786E';blue='#2259B3';purple='#7652A0';clay='#B04E35'
Z=W.parent/'smac_p6'
sm=load(Z/'outcomes.json')
tr=load(Z/'replay_scores.json')
q=load(W/'outcomes.json')
fig=plt.figure(figsize=(14,9.2),facecolor='white')
def txt(x,y,s,size=12,color=ink,b=False,**kw):
    fig.text(x,y,s,fontsize=size,color=color,fontproperties=bold if b else font,**kw)
txt(.05,.942,'BiCoSkill    /    反馈时机与跨队重放',23,ink,True)
txt(.05,.899,'00 只看起点       10 仅第二轮更新       01 仅第三轮更新       11 两轮均更新        ·        每条主路径共三次上层决策',12,sub)
txt(.05,.83,'A     Craftax-Coop 制剑率',16,ink,True)
txt(.05,.796,'每组 32 支队伍 × 2,048 局，单位为 %',11,sub)
txt(.545,.83,'B     持续反馈的额外收益',16,ink,True)
txt(.545,.796,'11 减对照，百分点。三项比较作 Bonferroni 校正',11,sub)
axes=fig.add_axes([.08,.525,.38,.223])
colors=[sub,purple,blue,green]
keys=['00','10','01','11']
def setup(ax,axis='y'):
    ax.grid(axis=axis,color=grid,zorder=0);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
setup(axes)
r=q['id']
for a,c in zip(keys,colors):
    v=[r['base']['pct']]+[r['f'+a+str(t)]['pct']for t in (1,2,3)]
    axes.plot(range(4),v,color=c,label=a,lw=2.7,marker='o',ms=6)
axes.set_xticks(range(4),['起点','第一轮','第二轮','第三轮'],fontproperties=font)
axes.legend(ncol=4,loc='upper left',frameon=False,fontsize=10,handlelength=1.3,columnspacing=1.2)
axes.set_ylim(min(r['base']['pct']-3,40),max(r['f'+a+'3']['pct']for a in keys)+10)
axes.set_xlim(-.12,3.13)
a=fig.add_axes([.632,.525,.31,.223])
setup(a,'x')
a.axvline(0,lw=1.4,ls='--',color=sub)
low=[0];high=[0]
for i,key in enumerate(['01','00','10']):
    v=q['primary']['f'+key];x=v['pp'];l,h=v['adjusted']
    low.append(l);high.append(h)
    col=green if l>0 else clay if h<0 else sub
    y=2-i
    a.plot([l,h],[y,y],lw=3,color=col);a.plot(x,y,'o',ms=8,color=col)
    a.text(x,y+.215,f'{x:+.2f}  [{l:+.2f}, {h:+.2f}]',ha='center',size=10.5,color=col)
a.set_ylim(-.42,2.67);a.set_xlim(min(low)-1.25,max(high)+1.25)
a.set_yticks([2,1,0],['仅末轮 01','起点 00','仅第二轮 10'],fontproperties=font)
txt(.05,.415,'C     课程能否跨队迁移',16,ink,True)
txt(.05,.38,'Craftax-Coop 终局制剑率，重放组在接收队重新训练',11,sub)
txt(.545,.415,'D     SMACv2 小试',16,ink,True)
txt(.545,.38,'2 追猎者 + 3 狂热者，4 个训练种子 × 80 局，仅作描述',11,sub)
def dots(left,width,groups):
    a=fig.add_axes([left,.122,width,.215]);setup(a,'x')
    yy=np.arange(len(groups))[::-1]
    vals=[v for _,v,_ in groups];lo=min(vals)-1.5;hi=max(vals)+max(3,(max(vals)-min(vals))*.3)
    a.set_xlim(lo,hi)
    a.set_yticks(yy,[k for k,_,_ in groups],fontproperties=font)
    for i,(lab,v,c)in zip(yy,groups):
        a.plot([lo,v],[i,i],color=grid,lw=2)
        a.plot([v],[i],'o',color=c,ms=8)
        a.annotate(f'{v+1e-9:.2f}%',(v,i),xytext=(9,-3.5),textcoords='offset points',color=c,size=10.5)
    a.set_ylim(-.45,len(groups)-.55)
dots(.145,.316,[(lab,r[k+'3']['pct'],c)for lab,k,c in [('本队 11','f11',green),('重放 11','m11',blue),('重放 00','m00',blue),('本队 00','f00',sub),('异队轨迹','foreign',purple)]])
dots(.631,.314,[(lab,sm['stats'][k]['pct'],c)for lab,k,c in [('本队 11','11',green),('仅末轮 01','01',blue),('仅第二轮 10','10',purple),('起点 00','00',sub),('全员 PPO','ppo',clay)]])
txt(.05,.04,'同一任务内等增量环境步。Craftax 区间按 16 个预训练种子对和共享布局重采样。SMACv2 复用 3 个历史起点。',11,sub)
fig.savefig(W/'results.pdf')
fig.savefig(W/'results.png',dpi=155)
