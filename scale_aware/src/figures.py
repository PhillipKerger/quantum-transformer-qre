"""Render figures from the saved cost ledgers."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from study import OUT
os.environ.setdefault('MPLCONFIGDIR',str(OUT.parent/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold',
                     'axes.titlelocation':'left','axes.titlepad':12,'axes.labelpad':6,'font.family':'DejaVu Sans',
                     'axes.edgecolor':'#acb9c4','axes.labelcolor':'#202d3c','text.color':'#15283a','pdf.fonttype':42})
navy='#0f668b';red='#b64f32';gold='#856528';gray='#4d6171'
def save(fig,name):
    for extension in ('png','pdf'):fig.savefig(OUT/(name+'.'+extension),dpi=170,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
def main():
    df=pd.read_csv(OUT/'resource_summary.csv')
    st=pd.read_csv(OUT/'synthetic_stress.csv')
    df=df.query('eps==.001 and n==256')
    st=st.query('eps==.001 and n==256 and b<=256')
    models=[('distil','DistilGPT2',navy),('gpt2','GPT-2 Small',red)]
    fig,ax=plt.subplots(2,2,figsize=(11.6,8.2),layout='constrained')
    fig.suptitle('How score scale changes the cost of one softmax row',fontweight='bold',fontsize=16)
    a,b,c,d=ax.ravel()
    for route,col in [('LCU',navy),('QSVT',red)]:
        r=st.query('route==@route')
        a.plot(r.b,r.degree,'o-',color=col,label=route+' · row error',ms=4)
        b.plot(r.b,r.log10_calls_fixed,'o-',color=col,label=route,ms=4)
    a.plot(r.b,r.degree_fixed_abs_QSVT,'--',color=gray,label='QSVT · fixed scalar error')
    a.set_yscale('log');a.set_ylabel('Sufficient polynomial degree')
    a.set_title('A   Degree depends on the error criterion')
    b.set_ylabel('log₁₀(score-oracle calls)');b.set_title('B   Amplification dominates at larger scales')
    for q in (a,b):
        q.set_xscale('log',base=2);q.set_xticks([1,4,16,64,256],['1','4','16','64','256'])
        q.set_xlabel('Synthetic score scale B');q.legend(frameon=False,fontsize=9)
    for model,lab,col in models:
        g=df.query("model==@model and route=='QSVT' and access=='matrix_S'").sort_values('t')
        c.plot(g.t,g.nll,'o-',label=lab,color=col,ms=5)
        d.plot(g.t,g.log10_calls_fixed_p50,'o-',label=lab,color=col,ms=5)
        h=g.query("condition=='useful'").iloc[0]
        for q,y in [(c,h.nll),(d,h.log10_calls_fixed_p50)]:
            q.scatter(h.t,y,s=110,facecolors='white',edgecolor=col,lw=2,zorder=4)
            q.scatter(h.t,y,s=13,color=col,zorder=5)
    c.set_title('C   Frozen-model prediction loss');c.set_ylabel('Mean target NLL (nats)')
    d.set_title('D   Full-domain QSVT with spectral loading');d.set_ylabel('Median log₁₀(score-oracle calls)')
    for q in (c,d):
        q.set_xlabel('Multiplier t of native attention logits');q.legend(frameon=False,fontsize=9)
    for q in ax.ravel():q.grid(axis='y',alpha=.18);q.set_axisbelow(True)
    fig.supxlabel('N = 256, row error budget 0.001. A–B use a balanced synthetic row. C–D use 20 matched documents.\nCircles with white interiors mark t = 0.75 and 0.85. Counts assume the observed partition sums and exclude data loading.',fontsize=9,color=gray)
    save(fig,'scale_and_cost')
    op=pd.read_csv(OUT/'operating_points.csv').query('eps==0.001 and Z_source=="observed"')
    sm=pd.read_csv(OUT/'bounded_extension.csv').query('eps==0.001 and Z_source=="observed" and domain=="QK_bound"')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.9),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
    fig.suptitle('What changes when the input oracle changes?',fontweight='bold',fontsize=16)
    for model,lab,col in models:
        g=op.query('model==@model')
        def point(name,route='QSVT',domain='full'):
            return g.query('access==@name and route==@route and domain==@domain').iloc[0]
        def dots(ax,rows):
            y=np.arange(len(rows))+(0.13 if model=='gpt2' else -0.13)
            lo=[row.log10_calls_fixed_p50 for row in rows]
            hi=[row.log10_calls_fixed_p95 for row in rows]
            ax.hlines(y,lo,hi,color=col,lw=2,alpha=.6)
            ax.scatter(lo,y,c=col,s=32,label=lab,zorder=3)
            ax.scatter(hi,y,facecolor='white',edgecolor=col,s=32,lw=1.5,zorder=3)
        dots(axes[0],[point('matrix_S','LCU','QK_bound'),sm.query('model==@model').iloc[0]])
        dots(axes[1],[point('overlap_raw'),point('overlap_centered'),point('range_diag')])
    a,b=axes
    a.set_yticks([0,1],['Local Taylor LCU','Smooth QSVT']);a.set_ylim(1.65,-.55);a.set_xlim(0,340)
    b.set_yticks([0,1,2],['Q/K overlap','Centered keys','Known range']);b.set_ylim(2.55,-.55);b.set_xlim(0,19)
    a.set_title('A   Spectral matrix access + Q/K bound');b.set_title('B   Direct diagonal access')
    a.set_xlabel('log₁₀(matrix score-oracle calls)');b.set_xlabel('log₁₀(diagonal-oracle calls)')
    for q in axes:q.grid(axis='x',alpha=.2);q.set_axisbelow(True)
    a.legend(loc='lower right',frameon=False,fontsize=9)
    fig.supxlabel('Filled dots show medians. Open dots show 95th percentiles. The panels use different query units and axis scales.\nN = 256, 20 documents, observed partition sums, fixed-point amplification. The cost of constructing each oracle is excluded.',fontsize=9,color=gray)
    save(fig,'access_comparison')
if __name__=='__main__':main()
