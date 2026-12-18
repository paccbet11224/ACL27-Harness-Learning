from analyze import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
def plot():
    d=pd.read_csv('cells.csv',dtype={'arm':str})
    fig,axs=plt.subplots(3,1,figsize=(10,8.4))
    fig.subplots_adjust(top=.85,bottom=.09,left=.21,right=.97,hspace=.69)
    fig.text(.035,.95,'Harness sensitivity by model',size=20,weight='bold',color='#132640')
    fig.text(.035,.909,'20 items per cell    /    switches H2, H3, H4, H5    /    outlines mark row maxima where scores vary',color='#35516c',size=11)
    for b,ax,title in zip(benches,axs,['ALFWorld    ·    success (%)','DBBench    ·    success (%)','ScienceWorld Easy    ·    signed final score']):
        v=d[d.bench==b].pivot(index='model',columns='arm',values='score').loc[models,arms].values
        if b!='sci':im=ax.imshow(v,aspect='auto',cmap='Blues',vmin=0,vmax=100)
        else:im=ax.imshow(v,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(0,-max(25,abs(v.min())),max(25,v.max())))
        ax.set_xticks(np.arange(8),arms);ax.set_yticks(np.arange(4),labels)
        ax.tick_params(length=0,pad=7,labelcolor='#203850')
        ax.tick_params(axis='x',labelfontfamily='monospace') if hasattr(matplotlib,'__version_info__') and matplotlib.__version_info__[:2]>=(3,9) else None
        ax.set_title(title,loc='left',pad=10,color='#132640',weight='bold',size=12)
        ax.spines[:].set_visible(False)
        for i,row in enumerate(v):
            for j,x in enumerate(row):
                r,g,bl,_=im.cmap(im.norm(x))
                ax.text(j,i,f'{x:.1f}' if b=='sci' else f'{x:.0f}',ha='center',va='center',color='white' if (r+2*g+bl)/4<.52 else '#112a42')
                if x==row.max() and np.ptp(row)>0:ax.add_patch(Rectangle((j-.48,i-.468),.96,.936,lw=1.8,fc='none',ec='#e69729'))
    fig.text(.035,.017,'Exploratory panel. Scores use separate scales. Each model used the same text interface within a benchmark.',size=9,color='#35516c')
    fig.savefig('pilot.png',dpi=175);plt.close(fig)
if __name__=='__main__':plot()
