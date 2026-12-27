from common4 import *
from matplotlib import use
use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'xtick.color':'#536982','ytick.color':'#536982','font.size':11})
q=load(W/'scores.json')
blue='#1C4B9E';green='#007F72';ink='#152F50';gray='#4E6482';light='#DCE5F0';violet='#874EB8';orange='#BA542C'
fig=plt.figure(figsize=(14,8.7),facecolor='white')
def text(x,y,s,size=12,c=ink,strong=False,**kw):
    fig.text(x,y,s,fontsize=size,color=c,fontproperties=bold if strong else font,**kw)
text(.042,.925,'队友变强之后，团队应该练什么？',24,strong=True)
text(.043,.877,'Craftax-Coop 第五轮   /   16 对独立种子   /   早期与后期矿工   /   每支队伍 2,048 个相同的留出开局',13,gray)
text(.043,.807,'01    只替换矿工',15,blue,True)
text(.367,.807,'02    七项预先指定的配对检验',15,blue,True)
x=q['id']
for i,(k,label,src) in enumerate([('mined','初始采铁率',x),('base','初始制剑率',x),('PPO','矿工冻结，队友均衡训练',q['single']),('commonGPT','矿工冻结，队友加练回炉',q['single'])]):
    y=.74-i*.105
    text(.045,y,label,11,gray)
    text(.045,y-.052,f"{src[k]['early']:.2f}%",18,ink,True)
    text(.137,y-.049,'→',17,gray)
    text(.192,y-.052,f"{src[k]['late']:.2f}%",18,green,True)
ax=fig.add_axes([.548,.392,.322,.384]);ax.tick_params(axis='both',length=0,pad=7)
keys=['mining','own_x','generation','selection','pre','late','stats']
for j,k in enumerate(keys):
    v=q['primary'][k]
    a,b=v['adjusted'];c=green if a>0 else (orange if b<0 else gray)
    ax.plot([a,b],[j,j],color=c,lw=2.4,solid_capstyle='round')
    ax.plot(v['pp'],j,'o',color=c,ms=7)
    ax.text(1.03,j,f"{v['pp']:+.2f}",ha='left',va='center',transform=ax.get_yaxis_transform(),color=c,fontsize=12,weight='bold')
ax.axvline(0,color=gray,lw=.9,zorder=0)
ax.set_yticks(range(7),['后期减早期采铁率','本侧方案减交换方案','GPT 生成减统计生成','同池 GPT 首选减统计首选','连续减预定','连续减仅末轮','连续减统计'],fontproperties=font,fontsize=11)
ax.set_ylim(6.5,-.5);ax.grid(axis='x',color=light,lw=.7);ax.set_axisbelow(True)
text(.365,.328,'横轴为百分点，线段为七项比较校正区间。绿色表示区间完全高于零。',10.5,gray)
text(.043,.267,'03    全员学习三轮后的制剑成功率',15,blue,True)
for i,(k,n)in enumerate(zip(['full','open','late','stats','ppo','matched','cross'],['连续反馈','预定课程','仅末轮反馈','统计生成','全员 PPO','同阶段异队','异阶段同队'])):
    p=.045+i*.134
    text(p,.208,n,11,gray)
    text(p,.15,f"{x[k+'3']['rate']:.2f}%",18,blue if not i else ink,True)
text(.045,.064,'上方单项采用独立复训结果。主实验共用初始策略，三轮各训练 3,072 局。置信区间按种子对和共享开局重采样 20,000 次。',10.5,gray)
for ext in ['png','pdf']:fig.savefig(W/('results.'+ext),dpi=155)
