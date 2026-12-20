"""Zoom in on sampled inverse-temperature operating regions, not continuous bounds."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--runs',nargs=2,default=['distil_refined256','gpt2_refined256']);p.add_argument('--output',default='comparison_refined256');a=p.parse_args();out=ROOT/'results'/a.output
fig,axs=plt.subplots(1,2,figsize=(10.5,4.3),layout='constrained');fig.suptitle('Refined operating regions at N=256 • 20 matched targets',fontsize=14,fontweight='bold')
for run in a.runs:
 d=json.loads((ROOT/'results'/run/'summary.json').read_text());s=sorted([x for x in d['results'] if x['n']==256 and x['mode']=='tau'],key=lambda x:x['t']);m=d['model'];color,label=('#146b93','DistilGPT2') if m=='distil' else ('#bb5438','GPT-2 Small');
 for ax,sub,key in [(axs[0],[x for x in s if .001<=x['t']<=.003],'predictive_tv_C_mean'),(axs[1],[x for x in s if .65<=x['t']<=1],'delta_nll_A_mean')]:
  ax.plot([x['t'] for x in sub],[x[key] for x in sub],'o-',ms=4.5,color=color,label=label)
  eligible=[x for x in sub if x[key]<=(.01 if ax==axs[0] else .1)]; point=(eligible[-1] if ax==axs[0] else eligible[0]);ax.scatter([point['t']],[point[key]],s=100,facecolor='none',edgecolor=color,linewidth=2,zorder=4)
  ax.annotate(f"t={point['t']:g}",(point['t'],point[key]),xytext=(14,-23) if ax==axs[0] and m=='distil' else (-30,16) if ax==axs[0] else (-10,13 if m=='distil' else -19),textcoords='offset points',ha='center',color=color,fontsize=10,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1.3),arrowprops=dict(arrowstyle='-',color=color,lw=.7))
axs[0].axhline(.01,ls='--',lw=1,color='.45');axs[0].set_title('A. Mean-emulation region');axs[0].set_ylabel('Predictive TV from C');axs[0].set_xlabel('Inverse-temperature multiplier t');axs[0].set_ylim(.003,.015);axs[0].set_xticks([.001,.0015,.002,.0025,.003]);
axs[1].axhline(.1,ls='--',lw=1,color='.45');axs[1].set_title('B. Native-utility region');axs[1].set_ylabel('NLL increase from A (nats)');axs[1].set_xlabel('Inverse-temperature multiplier t');axs[1].set_ylim(-.065,.49)
for ax in axs:ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.2);ax.legend(fontsize=9,loc='upper left' if ax==axs[0] else 'upper right')
fig.savefig(out/'threshold_detail.png',dpi=190);fig.savefig(out/'threshold_detail.pdf');plt.close(fig)
