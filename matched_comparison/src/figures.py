from common import *
from selection_light import selected
import numpy as np,pandas as pd
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
ink='#142D42';muted='#526578';sea='#087D79';red='#BF4A29';gray='#95A5B3';blue='#295AA6'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,
    'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#C2CCD5','axes.titleweight':'bold',
    'axes.titlecolor':ink,'axes.titlesize':13,'pdf.fonttype':42,'axes.labelsize':10,'axes.titlepad':10})
labels={'distil':'DistilGPT2','gpt2':'GPT-2 Small'}
def decorate(ax):
    ax.grid(axis='y',color='#E5EBEF',lw=.8);ax.set_axisbelow(True)
    ax.tick_params(length=3)
def savefig(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.23)
    fig.savefig(OUT/(name+'.png'),dpi=155,bbox_inches='tight',pad_inches=.23)
    fig.savefig(ROOT/'.cache'/(name+'.png'),dpi=92,bbox_inches='tight',pad_inches=.23)
    plt.close(fig)
def curve():
    f=pd.read_csv(OUT/'frontier.csv')
    s=pd.read_csv(OUT/'summary_test.csv')
    r=pd.read_csv(OUT/'replay_summary.csv')
    fig,axs=plt.subplots(3,2,figsize=(11.5,10.6),gridspec_kw=dict(height_ratios=[1,1,1]))
    fig.subplots_adjust(left=.15,right=.975,hspace=.67,wspace=.35,top=.864,bottom=.107)
    fig.text(.02,.965,'How much work preserves the prediction?',fontsize=21,weight='bold')
    fig.text(.02,.929,'Validation curves use 20 articles. Shading marks TV ≤ 0.05. The final panel uses 18 separate articles.',fontsize=11,color=muted)
    for j,k in enumerate(MODELS):
        g=f[f.model==k]
        for i,route in enumerate(('classical','centered')):
            ax=axs[i,j];decorate(ax)
            dat=g[(g.route==route)&(g.tv<=.16)].copy()
            native=dat[dat.candidate=='t1.0'].cost.iloc[0]
            dat['y']=dat.cost/(native if not i else 1.)
            dat=dat.sort_values('tv')
            color=sea if not i else blue
            ax.axvspan(0,.05,color='#E3F3EF');ax.axvline(.05,ls='--',color=sea,lw=1)
            if not i:dat=dat[(dat.candidate=='t1.0')|~dat.candidate.str.startswith('t0.')]
            keep=dat[dat.delta<=.10]
            front=keep[keep.y==keep.y.cummin()]
            ax.plot(front.tv,front.y,color=color,lw=1.8)
            ax.scatter(keep.tv,keep.y,color=color,s=34,edgecolors='white',zorder=3)
            bad=dat[dat.delta>.1]
            ax.scatter(bad.tv,bad.y,color=red,s=39,marker='x',zorder=3)
            name=selected(k,route);w=dat[dat.candidate==name].iloc[0]
            ax.scatter([w.tv],[w.y],facecolor='white',edgecolor=color,s=103,lw=2.2,zorder=4)
            ax.annotate(('Top-'+name[3:]) if not i else 't = '+name[1:],(w.tv,w.y),xytext=(15,12),textcoords='offset points',weight='bold',color=color,fontsize=10,bbox=dict(boxstyle='square,pad=.14',facecolor='white',edgecolor='none'))
            ax.set_xlim(-.005,.161);ax.set_xticks([0,.05,.1,.15]);ax.set_xlabel('Mean predictive TV from native')
            if not i:
                ax.set_ylim(.54,1.06);ax.yaxis.set_major_formatter(PercentFormatter(xmax=1));ax.set_ylabel('Attention MACs / native')
                ax.set_title(labels[k]+'   ·   Cached classical attention',loc='left',fontsize=12)
            else:
                ax.set_ylim(25,46);ax.set_yticks([25,30,35,40,45]);ax.set_ylabel('Median log₁₀ summed CCX')
                ax.set_title('Centered loader   ·   One state per head',loc='left',fontsize=12)
        ax=axs[2,j];decorate(ax);ax.axvspan(0,.05,color='#E3F3EF');ax.axvline(.05,ls='--',color=sea,lw=1)
        top=selected(k,'classical');t=selected(k,'centered')
        subset=s[s.model==k];q=r[(r.model==k)&(r.method=='sample_rounded')]
        entries=[subset[subset.candidate==name].iloc[0] for name in [top,t]]+[q[q.shots==v].iloc[0] for v in [435,15625]]
        for h,w in enumerate(entries):
            color=sea if w.tv<=.05 and w.delta<=.1 else red
            ax.errorbar(w.tv,3-h,xerr=[[w.tv-w.tv_lo],[w.tv_hi-w.tv]],fmt='o',color=color,capsize=3,lw=1.8,ms=6)
            ax.text(.092,3-h,f'{w.tv:.4f}',va='center',ha='left',color=color,weight='bold',fontsize=9.5)
        ax.set_xlim(0,.111);ax.set_ylim(-.5,3.5);ax.set_xticks([0,.025,.05,.075,.1]);ax.set_yticks(range(4),['15,625 shots','435 shots','Ideal t = '+t[1:],'Top-'+top[3:]])
        ax.set_title('Held-out predictions   ·   Mean and 95% interval',loc='left',fontsize=11.3)
        ax.set_xlabel('Mean predictive TV from native')
    fig.text(.02,.039,'Open circles mark validation choices. Crosses exceed the 0.10-nat NLL limit. Curves show the low-TV region only.',fontsize=9.5,color=muted)
    fig.text(.02,.016,'Shots refer to simulated sampling per attention head after angle rounding and polynomial truncation. No quantum hardware was timed.',fontsize=9.5,color=muted)
    savefig(fig,'quality_cost')
def heads():
    f=pd.read_csv(OUT/'hybrid_routing.csv');h=pd.read_csv(OUT/'head_rank.csv')
    fig,axs=plt.subplots(1,2,figsize=(11.6,4.3))
    fig.subplots_adjust(left=.075,right=.96,wspace=.25,top=.76,bottom=.23)
    fig.text(.02,.94,'One head dominates the centered-loader budget',fontsize=19,weight='bold')
    fig.text(.02,.86,'Ranked by validation cost at each selected temperature. Direct preparation adds one classical score pass per replaced head.',color=muted,fontsize=10)
    for j,k in enumerate(MODELS):
        name=selected(k,'centered');col=[sea,blue][j]
        g=f[(f.model==k)&(f.candidate==name)&(f.direct_heads<=32)]
        first=h[(h.model==k)&(h.candidate==name)].iloc[0]
        ax=axs[j];decorate(ax)
        ax.plot(np.arange(len(g)),g.log10_remaining_CCX_med,'o-',lw=2,color=col,markersize=6)
        for x,y in enumerate(g.log10_remaining_CCX_med):
            if x in (0,1,6):
                ax.annotate(f'{y:.1f}',(x,y),xytext=((12 if x==1 else 0),8),textcoords='offset points',ha='center',weight='bold',color=col)
        ax.set_title(labels[k]+'   ·   t = '+name[1:],loc='left',fontsize=12)
        ax.text(.98,.90,f'Highest cost   L{int(first.layer)} / H{int(first["head"])}',transform=ax.transAxes,ha='right',color=muted)
        ax.set_xticks(range(len(g)),g.direct_heads.astype(int));ax.set_xlabel('Heads switched to direct preparation')
        ax.set_ylim(8,44);ax.set_ylabel('Median log₁₀ remaining CCX')
    fig.text(.02,.028,'Exploratory result on 18 articles. Zero-based layer and head indices. Each replacement also adds 255 Ry and 254 CX gates.',color=muted,fontsize=9.5)
    savefig(fig,'head_concentration')
if __name__=='__main__':curve();heads()
