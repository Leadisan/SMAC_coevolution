"""Reproduce paper PDF and PNG from the two finished, rechecked score tables."""
from pathlib import Path
import os,csv,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np
matplotlib.rcParams.update({'pdf.fonttype':42,'axes.unicode_minus':False})
p=Path(__file__).resolve().parents[2]/'runs/p9_exchange'
def read(domain,f):
    with (p/domain/f).open(encoding='utf-8-sig') as fd:return list(csv.DictReader(fd))
navy='#162f45';slate='#506878';line='#d7e2e6';teal='#00776d';blue='#215fa6'
def font(n,b=False):
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',size=n)
fig=plt.figure(figsize=(13.8,7.05),facecolor='white')
def label(x,y,s,n=12,c=navy,b=False,align='left'):
    fig.text(x,y,s,ha=align,va='center',fontproperties=font(n,b),color=c)
def bar(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',transform=fig.transFigure,zorder=-1))
label(.045,.942,'BiCoSkill    /    P9 第二轮交叉交换',21,navy,True)
label(.955,.945,'新开局配对评估     ·     新增 LLM 调用 0 次',12,slate,False,'right')
label(.045,.877,'第一位表示战术部署，第二位表示训练需求。F 读取新执行反馈，O 只读起点证据。四种组合均保留全员 PPO。',12,slate)
bar(.045,.832,.91,.002,line)
primary=['FF-FO','FF-OF','FF-OO','FF-FO-OF+OO']
panels=[]
for dom in ('craft','smac'):
    summary=read(dom,'summary.csv')
    results={row['contrast']:row for row in read(dom,'contrasts.csv')}
    vals=[]
    for k in primary:
        x=results[k]
        vals.append([float(x[field]) for field in (('pp','bonf_low','bonf_high')if x['family']=='primary' else ('pp','ci_low','ci_high'))])
    panels.append((summary,np.asarray(vals)))
maximum=max(6,np.ceil(max(abs(v).max() for t,v in panels)/2)*2)
for i,(summary,vals) in enumerate(panels):
    x=.045+i*.47
    color=[teal,blue][i]
    left=navy
    label(x,.785,['Craftax-Coop   三人制剑','SMACv2   先锋分离'][i],16,color,True)
    label(x+.434,.785,['12 支队伍 × 2,048 个布局','18 次微调 × 80 个开局'][i],10,slate,False,'right')
    for j,r in enumerate(summary):
        l=x+j*.1105
        bar(l,.597,.103,.139,['#eaf5f3','#ebf2fa'][i] if j==0 else '#f3f6f7')
        label(l+.051,.71,r['arm'],11,color,True,'center')
        label(l+.051,.668,f"{float(r['pct']):.2f}%",15,navy,True,'center')
        label(l+.051,.623,f"{int(r['wins']):,} / {int(r['n']):,}",9,slate,False,'center')
    label(x,.543,'配对差值（百分点）',12,navy,True)
    label(x+.434,.543,'估计值和区间',10,slate,False,'right')
    ax=fig.add_axes([x+.12,.195,.157,.31])
    ax.set_xlim(-maximum*1.03,maximum*1.03);ax.set_ylim(-.5,3.5)
    ax.set_xticks([-maximum,0,maximum]);ax.set_yticks([])
    ax.tick_params(axis='x',length=0,pad=4,labelsize=9,labelcolor=slate)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.axvline(0,color='#90a6b3',lw=1,ls='--')
    for j,((eff,lo,hi),title) in enumerate(zip(vals,['反馈需求   FF − FO','反馈战术   FF − OF','联合替换   FF − OO','交互项'])):
        y=.195+(3.5-j)*.31/4
        label(x,y,title,10.5,navy if j<2 else slate,j<2)
        c=color if j<2 else '#788e9e'
        ax.errorbar(eff,3-j,xerr=[[eff-lo],[hi-eff]],marker='o' if j<2 else 's',ms=7 if j<2 else 5,
                    mfc=c if j<2 else 'white',mec=c,ecolor=c,elinewidth=2,capsize=3,linestyle='none')
        label(x+.434,y,f'{eff:+.2f}  [{lo:+.2f}, {hi:+.2f}]',10,c,j<2,'right')
bar(.045,.127,.91,.002,line)
label(.045,.086,'每个环境的前两项为预设主比较，区间已做 Bonferroni 校正。灰色为探索性比较，使用普通 95% 区间。交互项等于 FF − FO − OF + OO。',10.4,slate)
label(.045,.043,'共同首轮检查点，第二轮末冻结。原始提案的特征数可不同。SMACv2 的 18 个微调种子来自 3 个历史底座。',10.4,slate)
for fmt in ('pdf','png'):
    fig.savefig(p/('results.'+fmt),dpi=165)
