"""Plot inspected data counts and the measured CNN pilot without mixing cohorts."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
old=json.loads((ROOT/'analysis/preliminary_results.json').read_text())
cnn=json.loads((ROOT/'analysis/cnn_pilot/results.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(9.4,2.8),gridspec_kw={'width_ratios':[1.15,1]})
names=list(old['splits']['train']['classes'])
train=[old['splits']['train']['classes'][n] for n in names]
val=[old['splits']['validation']['classes'][n] for n in names]
y=np.arange(len(names))
axes[0].barh(y,train,color='#285778',label='Train')
axes[0].barh(y,val,left=train,color='#a8c4d4',label='Validation')
axes[0].set_yticks(y,names,fontsize=9);axes[0].invert_yaxis()
axes[0].set_xlabel('Images inspected',fontsize=9)
axes[0].set_title('(a) Stacked class counts',loc='left',fontsize=10,pad=30)
axes[0].legend(frameon=False,fontsize=8.5,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01))
clean=next(r['accuracy'] for r in cnn['pilot_conditions'] if r['condition']=='clean')
for kind,color,marker in [('brightness','#285778','o'),('saturation','#a45b37','s')]:
    points=sorted([(r['factor'],r['accuracy']*100) for r in cnn['pilot_conditions'] if r['condition']==kind]+[(1.,clean*100)])
    axes[1].plot([a for a,b in points],[b for a,b in points],color=color,marker=marker,markersize=4,label=kind.title())
axes[1].axvline(1,color='#888888',linestyle='--',linewidth=.7)
axes[1].set_title('(b) ResNet-18 plain pilot',loc='left',fontsize=10,pad=30)
axes[1].set_xlabel('Factor (1 = unchanged)',fontsize=9)
axes[1].set_ylabel('Validation accuracy (%)',fontsize=9)
axes[1].legend(frameon=False,fontsize=8.5,loc='lower center',ncol=2,bbox_to_anchor=(.5,1.01))
axes[1].set_ylim(0,100)
for ax in axes:
    ax.tick_params(labelsize=8.5)
fig.tight_layout(w_pad=2.2)
dest=ROOT/'assets/revised_preliminary_analysis.png'
fig.savefig(dest,dpi=240,bbox_inches='tight');plt.close(fig)
print(dest)

fig,ax=plt.subplots(figsize=(7.7,2.5))
for name,color,marker in [('brightness','#285778','o'),('saturation','#a45b37','s')]:
    points=[(r['factor'],r['accuracy']) for r in cnn['pilot_conditions'] if r['condition']==name]
    points.append((1.,clean));points.sort()
    ax.plot([p[0] for p in points],[100*p[1] for p in points],marker=marker,color=color,label=name.title(),linewidth=1.5)
ax.set_xlabel('Transformation factor (1 = unchanged)')
ax.set_ylabel('Validation accuracy (%)')
ax.set_title('Plain ResNet-18 pilot: 2,000 train / 1,000 validation')
ax.legend(frameon=False);fig.tight_layout()
fig.savefig(ROOT/'assets/cnn_pilot_sensitivity.png',dpi=240,bbox_inches='tight')
plt.close(fig)
