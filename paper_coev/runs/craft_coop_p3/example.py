from collections import Counter
from common3 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager,patches
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy,teal,red,gray='#172f4a','#007968','#b44828','#556980'
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':11,'text.color':navy,'pdf.fonttype':42})
fig=plt.figure(figsize=(12.6,6.5))
fig.text(.04,.91,'从轨迹发现新需求    /    矿工为什么一直没有交付？',weight='bold',fontsize=19)
fig.text(.041,.848,'团队 23101    ·    开发开局 157    ·    矿工正上方一格有墙，墙后是矿石。两次回放使用同一初态。',color=gray,fontsize=11)
labels=['等待','左','右','上','下','采集','求木','求石','交付','制剑']
board=np.load(W/'dev.npy')[157,2]
assert board.tolist()==[-2,0,1,1]
for n,(k,y,theme,title)in enumerate([('full2',.502,red,'第 2 轮后     矿工来回折返，战士只收到了木材'),('full3',.16,teal,'第 3 轮后     矿工从左侧绕行，第 6 步交石，第 7 步制剑')]):
    z=np.load(root(23101)/(k+'_dev.npz'))
    f=z['states'][:,157];a=z['actions'][:,157]
    assert f[-1,22]==n
    ax=fig.add_axes([.043,y-.01,.2,.281])
    ax.set_xlim(-2.55,2.55);ax.set_ylim(1.48,-2.55);ax.set_aspect('equal');ax.axis('off')
    for iy in range(-2,2):
        for ix in range(-2,3):
            color={(0,-2):'#e5d7a9',(0,-1):'#52677d'}.get((ix,iy),'#eef3f7')
            ax.add_patch(patches.Rectangle((ix-.48,iy-.48),.96,.96,fc=color,ec='none'))
    for ix,iy,label,col in [(0,-2,'矿石',navy),(0,-1,'墙','white'),(0,0,'起点',navy)]:ax.text(ix,iy+.26 if iy==0 else iy,label,ha='center',va='center',fontsize=9,color=col)
    xy=(f[0,6:8]-f[:,6:8])[:,::-1].astype(float)
    visits=Counter()
    for tick,(p,q)in enumerate(zip(xy,xy[1:]),1):
        if np.array_equal(p,q):continue
        key=tuple(sorted([tuple(p),tuple(q)]))
        if visits[key] and n==0:continue
        visits[key]+=1
        both=n==0 and p[1]==q[1]
        ax.annotate('',xy=q,xytext=p,arrowprops={'arrowstyle':'<->'if both else '->','color':theme,'linewidth':2,'shrinkA':3,'shrinkB':3})
    ax.scatter(*xy[-1],s=60,color=theme,zorder=4)
    if n:ax.text(-1.95,-2,'转向',ha='center',color=theme,fontsize=8)
    ax2=fig.add_axes([.264,y,.698,.242])
    ax2.set_xlim(-1.3,10);ax2.set_ylim(3,-.9);ax2.axis('off')
    ax2.set_title(title,loc='left',weight='bold',fontsize=13,color=theme,pad=6)
    for i,name in enumerate(['战士','采集者','矿工']):
        ax2.text(-.26,i+.5,name,ha='right',va='center',weight='bold')
        for t,code in enumerate(a[:,i]):
            if not i:ax2.text(t+.49,-.42,str(t+1),ha='center',va='center',color=gray,fontsize=10)
            post=f[t,22]==1
            hi=not post and (i==2 or code in [5,6,7,8,9])
            fc='white' if post else (theme if hi and code>=5 else ('#ebf5f2' if n else '#fbede7')if hi else '#f1f5f8')
            ax2.add_patch(patches.Rectangle((t+.025,i+.045),.94,.91,fc=fc,ec='none'))
            ax2.text(t+.49,i+.5,'·' if post else labels[code],ha='center',va='center',fontsize=10,color='white'if fc==theme else theme if hi else gray)
fig.text(.04,.076,'第三轮计划限制了会让矿工折返的旧技能，并加入绕障后继续前进的动作特征。箭头为实际位移，右侧为三人动作，表内圆点表示制剑后补齐的空步。',fontsize=10,color=gray)
fig.text(.04,.034,'这是模型看到过的开发案例。预定组第三轮也完成了该开局，组间收益只依据独立留出开局评估。',fontsize=10,color=gray)
for ext in ['png','pdf']:fig.savefig(W/('example.'+ext),dpi=135)
