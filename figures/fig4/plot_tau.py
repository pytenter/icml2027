"""One-column Figure 4. Input: the released tables/aggregate.csv for the nine-point sweep."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import csv
root=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'Liberation Sans','font.size':8.3,'text.color':'#20303c','axes.labelcolor':'#20303c','axes.edgecolor':'#4a5967','axes.linewidth':.6,'xtick.color':'#26333f','ytick.color':'#26333f','axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':7.3,'ytick.labelsize':7.7,'xtick.major.size':2.3,'ytick.major.size':2.3,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.pad':2,'ytick.major.pad':2,'mathtext.fontset':'stixsans','pdf.fonttype':42,'ps.fonttype':42})
with (root/'aggregate.csv').open() as f:
 records=[r for r in csv.DictReader(f) if r['scope']=='four' and r['metric']=='decode']
W,H=234,126
fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
ax=fig.add_axes([27/W,25/H,198/W,97/H])
ax.set_xlim(.188,.612)
ax.set_ylim(-6.48,1.63)
ax.set_yticks([-6,-4,-2,0,1])
ticks=np.arange(20,61,5)/100.
ax.set_xticks(ticks,labels=[f'{t:.2f}' for t in ticks])
ax.get_xticklabels()[4].set_fontweight('bold')
ax.set_axisbelow(True)
ax.grid(axis='y',color='#dfe6ea',linewidth=.45)
ax.axhline(0,color='#87929e',lw=.58)
ax.axvline(.4,color='#63707e',lw=.8,ls=(0,(3,2)))
ax.set_ylabel('Throughput change (%)',labelpad=1.6)
ax.set_xlabel(r'Drafting penalty $\tau$',labelpad=1.4)
for m,col,mark,ls in [('9B','#3569a2','o','-'),('4B','#138367','s',(0,(3,1.6)))]:
 r=sorted([q for q in records if q['model']==m],key=lambda q:float(q['tau']))
 x,y,lo,hi=[np.array([float(i[k]) for i in r]) for k in ('tau','gain_vs_040_pct','lo95','hi95')]
 assert np.allclose(x,ticks) and np.all(lo<=y) and np.all(hi>=y)
 ax.fill_between(x,lo,hi,lw=0,color=col,alpha=.135)
 ax.plot(x,y,marker=mark,color=col,lw=1.15,markersize=(4.2 if m=='9B' else 3.6),markeredgewidth=(.48 if m=='9B' else .89),markeredgecolor=('white' if m=='9B' else col),markerfacecolor=(col if m=='9B' else 'white'),linestyle=ls,label='Qwen3.5-'+m,zorder=3)
ax.legend(loc='lower right', frameon=False, handlelength=2.2,handletextpad=.52,labelspacing=.34,borderpad=.24,fontsize=7.8)
ax.annotate('Default',xy=(.4,-5.35),xytext=(-3,0),textcoords='offset points',ha='right',va='center',color='#556273',fontsize=7.45)
fig.savefig(root/'DraftLatch_Tau.pdf',metadata={'Title':'Sensitivity of decoding throughput to the drafting penalty'})
fig.savefig(root/'DraftLatch_Tau.png',dpi=240)
