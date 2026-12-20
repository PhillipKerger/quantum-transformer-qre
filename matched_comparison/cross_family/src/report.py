from pathlib import Path
import json,sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parents[1];out=D/'results'
sys.path.insert(0,str(D.parent/'src'))
from selection import ci
from common import digest
lock=json.loads((out/'locked.json').read_text())
assert lock['protocol']==digest(D/'protocol.json') and lock['calibration']==digest(out/'calibration.csv')
models=['pythia','opt','smol']
names=['Pythia-160M','OPT-125M','SmolLM2-135M']
rows=[]
for m in models:
    cal=pd.read_csv(out/f'{m}_wiki.csv');news=pd.read_csv(out/f'{m}_news.csv')
    for role,c in dict(native='t1.0',mean='t0.0',fixed='t0.9',**lock['choices'][m]).items():
        a=cal[cal.candidate==c];b=news[news.candidate==c]
        assert len(a)==len(b)==32
        r=dict(model=m,route=role,candidate=c,n=len(b),cal_tv=a.tv.mean(),cal_delta=a.delta.mean(),
               macs=b.macs.iloc[0],macs_ratio=b.macs.iloc[0]/news[news.candidate=='t1.0'].macs.iloc[0],
               log10_loader_ccx=b.log10_total.median() if b.log10_total.notna().any() else None)
        for k in ['nll','delta','tv','agree']:
            r[k]=b[k].mean()
            r[k+'_lo'],r[k+'_hi']=ci(b[k].values)
        r['pass_mean']=r['delta']<=.1 and r['tv']<=.05
        r['upper_pass']=r['delta_hi']<=.1 and r['tv_hi']<=.05
        rows.append(r)
d=pd.DataFrame(rows);d.to_csv(out/'transfer.csv',index=False)
print(d[['model','route','candidate','delta','delta_lo','delta_hi','tv','tv_lo','tv_hi','pass_mean','upper_pass','log10_loader_ccx']].round(5).to_string(index=False))
a=pd.read_csv(out/'worst_head.csv')
s=a.groupby('model')[['B','score_maxabs','score_ratio','qnorm','key_radius','lower','logZ','degree','bits','log10_largest','log10_total','log10_total_exact_Z']].median()
s['max_row_tv']=a.groupby('model').max_native_row_tv.max()
s.to_csv(out/'scale_audit.csv')
print(s.to_string())
ink='#142D42';muted='#526578';sea='#087D79';red='#BF4A29';blue='#295AA6'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#C2CCD5','font.size':10,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(11.7,5.3))
fig.subplots_adjust(left=.205,right=.965,wspace=.17,top=.76,bottom=.25)
fig.text(.02,.932,'Which choices transfer from WikiText to news?',fontsize=20,weight='bold')
fig.text(.02,.859,'32 calibration articles and 32 test articles. Each model is compared with its own native predictions.',color=muted,fontsize=11)
g=d[d.route.isin(['classical','centered'])].reset_index(drop=True)
labs=[]
for j,rec in g.iterrows():
    tag=rec.candidate.replace('top','Top-').replace('t0.','t = 0.')
    labs.append((names[j//2] if j%2==0 else '')+'    '+tag)
for ax,key,cap,title in zip(axs,['tv','delta'],[.05,.10],['Predictive TV','NLL change (nats)']):
    left=min(0.,g[key+'_lo'].min()-.015) if key=='delta' else 0.
    right=max(cap*1.25,g[key+'_hi'].max()+.006)
    ax.axvspan(left,cap,color='#E9F6F2');ax.axvline(cap,ls='--',lw=1,color=sea)
    for j,r in g.iterrows():
        y=5-j
        color=blue if r[key]<=cap else red
        ax.errorbar(r[key],y,xerr=[[r[key]-r[key+'_lo']],[r[key+'_hi']-r[key]]],fmt='o',ms=6,lw=1.7,capsize=3,color=color)
        ax.scatter(r['cal_'+key],y+.18,marker='D',color='white',edgecolor=muted,s=30)
    ax.set_ylim(-.55,5.6);ax.set_xlim(left,right)
    ax.set_yticks(range(5,-1,-1),labs if key=='tv' else ['']*6)
    for line in [1.5,3.5]:ax.axhline(line,color='#D6E2E7',lw=.8)
    ax.set_title(title+'   ·   cap '+f'{cap:.2f}',loc='left',weight='bold',fontsize=12)
    ax.tick_params(axis='y',length=0)
    if key=='delta':ax.set_xticks([-.05,0,.05,.1])
fig.text(.02,.121,'Open diamonds show calibration means. Dots and bars show test means and 95% document bootstrap intervals.',color=muted,fontsize=10)
fig.text(.02,.065,'Shading marks the allowed range. Temperature results use FP32 attention before quantum approximation or sampling.',color=muted,fontsize=10)
for ext in ('png','pdf'):fig.savefig(out/f'transfer.{ext}',bbox_inches='tight',pad_inches=.27,dpi=155)
fig.savefig(D.parent/'.cache/transfer.png',bbox_inches='tight',pad_inches=.27,dpi=92)
