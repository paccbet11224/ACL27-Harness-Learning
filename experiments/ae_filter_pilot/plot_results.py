"""Publication-style standalone figures from saved measured outputs."""
import json
import os
import numpy as np
from common import ROOT
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/matplotlib_cache'))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

s=json.loads((ROOT/'results/summary.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
fig,axs=plt.subplots(2,2,figsize=(12,8.2),constrained_layout=True)
labels=['All context','BM25 top-4','Baseline router','Baseline + AE']
names=['h0','hF','B','B_AE']
colors=['#8796A5','#C3A365','#4678A9','#258A78']
y=np.array([s['policies'][k]['f1']['mean']*100 for k in names])
ci=np.array([s['policies'][k]['f1']['ci95'] for k in names])*100
axs[0,0].bar(labels,y,color=colors,width=.64)
axs[0,0].errorbar(range(4),y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='none',ecolor='#263544',capsize=4)
for i,v in enumerate(y):axs[0,0].text(i,v+1,f'{v:.2f}',ha='center',fontweight='bold')
axs[0,0].set(ylabel='Answer F1 (0-100)',ylim=(0,min(100,max(ci[:,1])+10)),title='Held-out answer quality')
axs[0,0].tick_params(axis='x',labelsize=9)

contrasts=['primary_B_AE_minus_B','B_AE_minus_fixed_best','hF_minus_h0']
clabels=['+AE vs baseline (primary)','+AE vs dev-selected fixed','Filter vs all context']
for i,k in enumerate(contrasts):
    z=s['contrasts'][k];v=z['mean']*100;lo,hi=np.array(z['ci95'])*100
    axs[0,1].errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#258A78' if i==0 else '#8796A5',capsize=5,markersize=7)
    axs[0,1].text(hi+.4,i,f'{v:+.2f} [{lo:+.2f}, {hi:+.2f}]',va='center',fontsize=9)
axs[0,1].axvline(0,color='#C84A40',linestyle='--',linewidth=1)
axs[0,1].set(yticks=range(3),yticklabels=clabels,xlabel='F1 difference (percentage points)',title='Paired 95% bootstrap intervals')
if s['primary_positive_questions']==0 and s['primary_negative_questions']==0:
    axs[0,1].set_title('Paired 95% bootstrap intervals\nPrimary scores match on every observed question',fontsize=10)
axs[0,1].invert_yaxis()
axs[0,1].margins(x=.7,y=.35)
axs[0,1].set_xlim(-20,20)

counts=[s['dataset'][k] for k in ['beneficial','tied','harmful']]
axs[1,0].bar(['Filtering helps','No F1 change','Filtering hurts'],counts,color=['#258A78','#B5BEC6','#C56B64'],width=.6)
for i,v in enumerate(counts):axs[1,0].text(i,v+.8,str(v),ha='center',fontweight='bold')
axs[1,0].set(ylabel='Number of held-out questions',ylim=(0,max(counts)*1.15+1),title='Observed effect of the fixed filter')

cost=[s['policies'][k]['mean_model_call_seconds'] for k in names]
axs[1,1].bar(labels,cost,color=colors,width=.64)
for i,v in enumerate(cost):axs[1,1].text(i,v+.015,f'{v:.3f}s',ha='center',fontweight='bold')
axs[1,1].set(ylabel='Measured model-call wall time / question',ylim=(0,max(cost)*1.2),title='Replayed deployment cost (includes probe)')
axs[1,1].tick_params(axis='x',labelsize=9)
for ax in axs.flat:ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Does attention entropy improve the choice to filter context?\nQwen3-8B | 200 held-out HotpotQA questions | frozen greedy decoding',fontsize=14,fontweight='bold')
ROOT.joinpath('figures').mkdir(exist_ok=True)
fig.savefig(ROOT/'figures/results.png',dpi=220)
fig.savefig(ROOT/'figures/results.pdf')
print('Saved figures/results.png and results.pdf')
