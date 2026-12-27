"""Two exploratory matched-episode examples, based only on actual observations."""
from core import *
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch
from matplotlib.lines import Line2D
from transfer import signals,blank
from functools import lru_cache
@lru_cache(None)
def font(pt,bold=False):
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',size=pt)
blue='#2165A5';teal='#007963';red='#BA4325';dark='#132E45';sub='#4D6576';grey='#6F8094'
fig=plt.figure(figsize=(13,7.5),facecolor='white')
def txt(x,y,s,sz=12,c=dark,b=False,ha='left'):
    fig.text(x,y,s,fontproperties=font(sz,b),color=c,ha=ha,va='center')
def line(x0,x1,y):
    fig.add_artist(Line2D([x0,x1],[y,y],transform=fig.transFigure,color='#DCE6ED',lw=.9))
txt(.05,.938,'同一个接应动作，两个相反的结局',22,dark,True)
txt(.95,.938,'SMACv2   /   31103   /   远距离狂热者先锋',11,sub,False,'right')
txt(.05,.869,'第 0 步，先锋 4 改向西撤。后排 3 首次满足接应条件的时刻从第 8 步提前到第 7 步。此时，新技能把它的移动方向从北改为东。',12)
line(.05,.95,.829)
d=Z/'held'/'31103'
t=read(path(31103)/'B.plan.json')['invent']
data={k:read(d/(k+'.json'))['episodes'] for k in ['BB','only_old','minusP','minusPD']}
obs={}
for k in data:
    with np.load(d/(k+'.npz'))as a:
        q={v:a[v] for v in a.files}
    _,_,ev,_=signals(t,q['o'],q['av'],q['prev'],q['t'],q['lead'],blank())
    obs[k]=(q,ev[0][:,:,1])
for col,i in enumerate([23,11]):
    x=.05+col*.47
    e=data['BB'][i]
    assert e['slot']==4 and e['vanguard']=='zealot'and e['far']
    txt(x,.783,'开局  '+str(e['seed']),13,dark,True)
    txt(x+.42,.783,'挽回一局' if col==0 else '丢掉一局',14,[teal,red][col],True,'right')
    for k,(q,m)in obs.items():
        a=q['ep']==i
        assert np.flatnonzero(m[a,3])[0]==(7 if k in ['BB','only_old'] else 8)
        assert q['act'][a,4][0]==(5 if k in ['BB','only_old'] else 4)
    q=obs['BB'][0]
    assert q['act'][q['ep']==i,3][7]==4
    w=obs['only_old'][0]
    assert w['act'][w['ep']==i,3][7]==2
    row=q['o'][(q['ep']==i)&(q['t']==7)][0]
    assert row[3,90]==1
    assert np.array_equal(row,w['o'][(w['ep']==i)&(w['t']==7)][0])
    friend=(row[4,87:89]-row[3,87:89])*32
    E=row[3,4:49].reshape(5,9)
    en=E[E[:,4]>0,2:4]*9
    assert len(en)==2
    ax=fig.add_axes([x,.352,.42,.38])
    ax.set_xlim(-3.5,9.5);ax.set_ylim(-1.55,7.15);ax.set_aspect('equal')
    ax.set_xticks(np.arange(-3,10));ax.set_yticks(np.arange(-1,8))
    ax.grid(color='#E1E8EF',lw=.65,zorder=0);ax.set_facecolor('#f7fafc')
    ax.tick_params(labelbottom=False,labelleft=False,length=0)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.scatter(*friend,c=blue,s=166,zorder=4,edgecolors='white',lw=1.2)
    ax.scatter(en[:,0],en[:,1],c=red,s=106,marker='D',zorder=5,edgecolors='white',lw=1)
    ax.scatter(0,0,c=teal,s=157,marker='s',edgecolors='white',lw=1,zorder=8)
    def note(x0,y,s,c,align='center'):
        ax.text(x0,y,s,color=c,ha=align,va='center',fontproperties=font(10,True),zorder=9)
    note(friend[0]-.43,friend[1]+.1,'先锋 4',blue,'right')
    note(0,-.78,'后排 3',teal)
    for target,c,ls in [((0,2.82),grey,'--'),((2.82,0),teal,'-')]:
        ax.add_patch(FancyArrowPatch((0,0),target,arrowstyle='-|>',mutation_scale=17,lw=2.4,ls=ls,color=c,zorder=6))
    note(-.4,1.68,'原动作',grey,'right')
    note(2.22,.63,'新动作',teal)
    txt(x,.289,'后排看见两名敌人，蓝点为己方先锋',10,sub)
    line(x,x+.42,.257)
    for j,(key,label) in enumerate([('minusPD','两项都关'),('minusP','只开接应'),('only_old','只开后撤'),('BB','两项都开')]):
        won=data[key][i]['win']
        assert won==int(j==3-col)
        xx=x+(j+.5)*.105
        txt(xx,.213,label,10.5,sub,False,'center')
        txt(xx,.166,'胜' if won else '负',13,teal if won else '#7c8997',True,'center')
line(.05,.95,.12)
txt(.05,.071,'逐队员事后复核   ·   第 7 步行动前，以后排 3 为原点。红菱形为它可见的敌人。箭头只表示移动命令方向。其余旧技能与模型权重保持不变。',10.1,sub)
for ext in ['png','pdf']:fig.savefig(Z/('handoff.'+ext),dpi=142)
