from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'text.color':'#152D40','xtick.color':'#29485A','ytick.color':'#29485A'})
navy='#152D40';teal='#14796B';gold='#CC6A24'
def header(f,title,desc):
    f.text(.055,.932,title,fontsize=21,weight='bold')
    f.text(.055,.866,desc,fontsize=11,color='#38596B')
def draw_alf(d):
    d=d.pivot_table(index='model',columns='arm',values='acc').reindex(['Qwen2.5-3B-Instruct','Qwen3-8B','Qwen3-14B-AWQ'])
    assert d.notna().all().all() and d.shape==(3,16)
    order=sorted(d.columns,key=lambda v:(v[-2],v))
    x=d[order].values*100
    f=plt.figure(figsize=(13.5,5.4))
    header(f,'ALFWorld  |  同一组 20 道题上的成功率（%）','每行是一个模型，每列是一种配置。四位数字依次代表 H2、H3、H4 和 H5，1 表示开启。')
    ax=f.add_axes([.204,.238,.747,.433])
    cmap=LinearSegmentedColormap.from_list('scale',['#F2F6F8','#BBDDDC','#4CA99E','#006C61','#13344E'])
    ax.imshow(x,aspect='auto',vmin=0,vmax=100,cmap=cmap)
    ax.set_yticks(range(3),labels=d.index)
    ax.set_xticks(range(16),labels=[k[2:] for k in order])
    ax.tick_params(axis='both',length=0,pad=10)
    for j in range(16):
        for i in range(3):
            ax.text(j,i,str(round(x[i,j])),ha='center',va='center',fontsize=13,color='white' if x[i,j]>=50 else navy,weight='bold')
    for j in range(15):ax.axvline(j+.5,color='white',lw=4 if j==7 else 1)
    for i in [.5,1.5]:ax.axhline(i,color='white',lw=1)
    for j in (0,1):ax.text(.25+j*.5,1.10,('H4 关闭','H4 开启')[j],ha='center',transform=ax.transAxes,color=teal if j else navy,weight='bold',size=13)
    for sp in ax.spines.values():sp.set_visible(False)
    f.text(.055,.06,'20 题中每题对应 5 个百分点。全题最高分仅用于描述，不能代表新题上的预期收益。',fontsize=11,color='#38596B')
    f.savefig('alf_matrix.png',dpi=160)
def draw_replay():
    f=plt.figure(figsize=(12,5.45))
    header(f,'主动探测相对不同策略的得分差','按底座家族和题目双重留出。横轴为 CAP 减去对照策略的分数，以百分点计。')
    d=pd.read_csv('audit.csv')
    for i,(dom,title) in enumerate([('DB','DBBench  ·  8 次探测'),('CMU','CMU  ·  5 次探测')]):
        v=d[d.domain==dom].groupby('model').mean(numeric_only=True)
        ax=f.add_axes([.155+i*.46,.235,.29,.405])
        ax.set_title(title,fontsize=13,weight='bold',pad=18)
        ax.axvline(0,color='#95A9B0',lw=1.2)
        for j,col in enumerate(['pop','random','independent','screen','top3']):
            diff=(v.cap-v[col]).values*100
            l,r=np.quantile(np.random.default_rng(1214).choice(diff,(20000,len(v))).mean(1),[.025,.975])
            color=teal if l>0 else gold if r<0 else '#657E8A'
            ax.plot([l,r],[j,j],lw=2.6,color=color)
            ax.scatter(diff.mean(),j,s=52,color=color,zorder=3)
            ax.text(1.02,j,f'{diff.mean():+.2f}',transform=ax.get_yaxis_transform(),va='center',color=color,weight='bold')
        ax.set_yticks(range(5),['历史最优','随机锚点','独立先验','同预算筛选','只筛前三'])
        ax.set_ylim(4.6,-.6);ax.set_xlim(*[(-1,1),(-1.25,5)][i])
        ax.tick_params(length=0,pad=7);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.15)
        for sp in ax.spines.values():sp.set_visible(False)
    f.text(.055,.049,'线段为按模型重采样的 95% 描述性区间。模型之间可能共享底座。历史最优不探测，筛前三用 3 次探测。',fontsize=10,color='#38596B')
    f.savefig('cap_controls.png',dpi=160)
if __name__=='__main__':
    draw_replay()
    if Path('alf_cells.csv').exists():draw_alf(pd.read_csv('alf_cells.csv'))

def draw_warm():
    data=pd.read_csv('masked_local_summary.csv')
    f=plt.figure(figsize=(11,5.6))
    header(f,'ALFWorld  |  热启动的优势集中在早期','本地 14B 每轮切换一个组件，禁止重复。圆点表示已完成的评价，横线表示沿用上一次的配置。')
    ax=f.add_axes([.10,.236,.71,.525])
    for method,label,color in [('scratch','从头搜索',gold),('pop','历史最优','#345487'),('cap','CAP',teal)]:
        v=data[data.method==method]
        x=v.episodes.to_numpy();y=v.acc.to_numpy()*100
        ax.step(x,y,where='post',linewidth=2.1,color=color,label=label,marker='o',markersize=6)
        if method=='scratch':ax.text(x[0]+.7,y[0]+1,'6.67%',color=color)
        if method=='cap':ax.text(x[0]+.3,y[0]+5,'78.17%',color=color)
        if method=='pop':ax.text(x[0]-.7,y[0]+5,'75.83%',color=color)
    ax.set_xticks([7,14,15,21,22,28,29,36]);ax.set_xlim(5.5,37.5);ax.set_ylim(0,92)
    ax.set_yticks([0,20,40,60,80],labels=['0%','20%','40%','60%','80%'])
    ax.set_axisbelow(True);ax.grid(axis='y',color='#D1DFE4')
    ax.set_xlabel('累计目标模型评价次数（含初始验证和探测）',labelpad=8)
    ax.tick_params(length=0,pad=5,labelsize=10)
    ax.legend(loc='center left',bbox_to_anchor=(1.02,.5),frameon=False)
    for sp in ax.spines.values():sp.set_visible(False)
    f.text(.055,.033,'三模型均值。每种起点验证 7 次，每轮另评 7 次。CAP 额外计入 8 次探测。测试评分使用缓存。',fontsize=10,color='#38596B')
    f.savefig('warm.png',dpi=135)
if __name__=='__main__' and Path('masked_local_summary.csv').exists():draw_warm()
