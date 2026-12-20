"""Read the saved audit tables and plot time-independent resource measures."""
from resources import OUT,ROOT
import os
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
 'axes.labelpad':5,'axes.titlepad':10,'axes.titleweight':'bold','axes.titlelocation':'left',
 'axes.edgecolor':'#a8b8c1','axes.labelcolor':'#192e40','text.color':'#192e40','pdf.fonttype':42})
colors=['#007977','#b94a29']
models=[('distil','DistilGPT2',0.75),('gpt2','GPT-2 Small',0.85)]
s=pd.read_csv(OUT/'schedules.csv').query('split=="heldout" and n==256 and schedule=="groups16"')
fig,axes=plt.subplots(2,2,figsize=(11.6,8.2),layout='constrained')
fig.suptitle('Centered keys reduce updates, but coherent access remains costly',fontsize=16,fontweight='bold')
a,b,c,d=axes.ravel()
for ax,(m,label,t),col in zip([a,b],models,colors):
    g=s.query('model==@m and t==@t').set_index('center').loc[['raw','fresh','frozen']]
    y=np.arange(3)
    lo=g.log10_calls_p50.to_numpy();hi=g.log10_calls_p95.to_numpy()
    ax.hlines(y,lo,hi,color=col,lw=2,alpha=.7)
    ax.scatter(lo,y,s=42,c=col,zorder=4)
    ax.scatter(hi,y,s=42,facecolor='white',edgecolor=col,lw=1.5,zorder=4)
    for i,(x,r) in enumerate(zip(lo,hi)):
        ax.annotate(f'{10**x:.2g}',(x,i),xytext=(0,9),textcoords='offset points',color=col,ha='center')
        ax.annotate(f'{10**r:.2g}',(r,i),xytext=(0,9),textcoords='offset points',color=col,ha='center')
    ax.set_yticks(y,['Uncentered','Updated mean','Frozen mean'])
    ax.set_ylim(2.46,-.55);ax.set_xlim(4,19.4)
    ax.set_title(f'{label}   •   t = {t:g}')
    ax.set_xticks([4,7,10,13,16,19],[r'$10^{%d}$'%i for i in [4,7,10,13,16,19]])
    ax.set_xlabel('Diagonal calls per row     •     filled median, open p95')
    ax.grid(axis='x',alpha=.2)
u=pd.read_csv(OUT/'lookup_designs.csv').query('n==256 and bits==26 and lookup_cap!="unlimited"')
c.plot(u.logical_peak_oracle,u.lookup_toffoli,'o-',color='#235985',ms=6)
for x,y,align in [(55,65480,(10,-4)),(441,8188,(-54,38)),(856,7996,(-92,15))]:
    c.annotate(f'{x} wires, {y:,} CCX',(x,y),xytext=align,textcoords='offset points',fontsize=9,
     bbox=dict(facecolor='white',alpha=.95,edgecolor='none',pad=1.2))
c.set_title('Coherent lookup choices at 26 bits')
c.set_xlabel('Logical wires for a controlled oracle')
c.set_ylabel('Lookup CCX per call')
c.set_ylim(0,72000);c.set_xticks([55,234,441,856]);c.grid(axis='y',alpha=.2)
c.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{int(x):,}'))
h=pd.read_csv(OUT/'cache_updates.csv').query('split=="heldout" and t<1').sort_values('model')
values=[h.fresh_updates_p50.iloc[0],*h.mean_frozen_updates]
bars=d.barh([0,1,2],values,height=.46,color=['#8393a1',*colors])
d.set_yticks([0,1,2],['Rebuild all','Frozen · DistilGPT2','Frozen · GPT-2'])
d.invert_yaxis();d.set_xscale('log');d.set_xlim(1000,2100000)
for i,x in enumerate(values):d.text(x*1.08,i,f'{x:,.0f}',va='center',fontsize=9)
d.set_title('Mean key-table writes over 32 inserts')
d.set_xlabel('Angle words written after the first 224 keys');d.grid(axis='x',alpha=.2)
for ax in axes.ravel():ax.set_axisbelow(True)
fig.supxlabel('20 held-out articles, N = 256, head width 64, row error budget 0.001. Calls use 16-key group bounds.\nLookup counts exclude the controlled rotation surcharge. Writes exclude initial table construction.',fontsize=9,color='#4c5d69')
for ext in ['pdf','png']:fig.savefig(OUT/f'oracle_audit.{ext}',dpi=180,bbox_inches='tight')
