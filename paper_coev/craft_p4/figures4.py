"""Figures generated exclusively from the locked analysis outputs."""
from common4 import *
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy,teal,red,gray,gold,blue='#172f4a','#007968','#b44828','#556980','#9a581c','#4162ab'
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':navy,'xtick.color':gray,'ytick.color':gray,'axes.unicode_minus':False,'pdf.fonttype':42})
scores=load(W/'scores.json')
def records(name):return list(csv.DictReader((W/name).open(encoding='utf-8-sig')))
profiles=records('profiles.csv')
labels=dict(full='连续反馈',late='仅末轮',open='预定课程',ppo='全员 PPO',stats='统计规则',matched='同配置重放',yoked='异配置重放')
palette=dict(full=teal,late=red,open=blue,ppo=gray,stats=gold,matched='#7752a4',yoked='#7895bd')
def heading(ax,s):
    ax.set_title(s,loc='left',pad=15,weight='bold',fontsize=14)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e2e9ee',lw=.8)
    ax.tick_params(length=0,pad=6)
def export(fig,stem):
    fig.savefig(W/(stem+'.png'),bbox_inches='tight',dpi=175)
    fig.savefig(W/(stem+'.pdf'),bbox_inches='tight')
    plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(16,4.6),gridspec_kw={'width_ratios':[1.08,1.16,1.3]})
fig.subplots_adjust(wspace=.36)
ax=axes[0]
heading(ax,'A   未见开局的逐轮完成率')
for arm in ['stats','ppo','open','late','full']:
    y=[scores['id']['rate'][arm+str(t)]for t in range(1,5)]
    ax.plot(range(1,5),y,lw=2.4 if arm=='full' else 1.75,label=labels[arm],color=palette[arm],
       marker='o' if arm!='late' else 's',ms=4.8,ls='--' if arm in ['late','ppo']else '-')
ax.set_xticks([1,2,3,4],['首轮','第二轮','第三轮','末轮'])
ax.set_yticks(np.arange(0,101,20),[str(v)+'%'for v in range(0,101,20)])
ax.set_ylim(-2,102)
handles,names=ax.get_legend_handles_labels()
ax.legend(handles[::-1],names[::-1],frameon=False,ncol=3,fontsize=9,loc='upper center',bbox_to_anchor=(.49,-.1))
ax=axes[1]
heading(ax,'B   末轮完成率')
arms=list(labels)
for panel,off,color,legend in [('id',-.17,navy,'原配置'),('ood',.17,'#229985','未见配置')]:
    v=[scores[panel]['rate'][arm+'4']for arm in arms]
    ax.barh(np.arange(len(arms))+off,v,height=.29,color=color,label=legend)
    for i,val in enumerate(v):
        ax.text(val+1,i+off,f'{val:.1f}',va='center',fontsize=9,color=color)
ax.set_xlim(0,111)
ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
ax.set_yticks(range(len(arms)),list(labels.values()))
ax.invert_yaxis()
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2,frameon=False,fontsize=10)
ax=axes[2]
heading(ax,'C   连续反馈相对各组的差值（百分点）')
out=[]
for panel in ('id','ood'):
    for arm in ['late','open','ppo','stats']:
        x=scores[panel]['contrasts'][arm]
        out.append((('ID' if panel=='id' else 'OOD')+' · '+labels[arm],x['pp'],*x['adjusted']))
ax.set_yticks(range(8),[a[0] for a in out],fontsize=10)
ax.set_ylim(7.65,-.7)
ax.axvline(0,color=gray,lw=.9)
ax.axhline(3.5,color='#d4e0e7',lw=1)
mi=min(0,min(r[2]for r in out))
ma=max(0,max(r[3]for r in out))
span=ma-mi
ax.set_xlim(mi-.08*span,ma+.3*span)
for i,(_,mid,lo,hi)in enumerate(out):
    color=teal if lo>0 else red if hi<0 else gray
    ax.plot([lo,hi],[i,i],color=color,lw=2.4)
    ax.scatter(mid,i,color=color,s=42,zorder=4)
    ax.text(hi+.025*span,i,f'{mid:+.1f}',va='center',fontsize=10,color=color)
ax.text(0,-.17,'按队伍与开局配对重采样，8 项比较共同校正',transform=ax.transAxes,fontsize=10,color=gray)
export(fig,'evidence')
fig,axes=plt.subplots(1,2,figsize=(11.5,4.0))
fig.subplots_adjust(wspace=.36)
for ax,(k,title) in zip(axes,[('late','仅末轮反馈'),('open','预定课程')]):
    heading(ax,'连续反馈减'+title+'（百分点）')
    ax.grid(False)
    mat=np.array([float(row['full'])-float(row[k])for row in profiles if row['panel']=='ood']).reshape(4,4)
    peak=max(1,np.abs(mat).max())
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(mat,cmap=LinearSegmentedColormap.from_list('dev',[red,'#fafbfc',teal]),vmin=-peak,vmax=peak,aspect='auto')
    ax.set_xticks(range(4),['001','010','100','111'])
    ax.set_yticks(range(4),['000','011','101','110'])
    ax.set_xlabel('未见配置',color=gray)
    ax.set_ylabel('训练配置',color=gray)
    for i in range(4):
        for j in range(4):
            ax.text(j,i,f'{mat[i,j]:+.1f}',ha='center',va='center',fontsize=12,color='white'if abs(mat[i,j])>.6*peak else navy)
export(fig,'transfer')
