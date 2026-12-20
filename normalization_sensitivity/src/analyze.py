"""Compare completed matched-model runs and render the temperature/emulation tradeoff."""
import argparse,csv,json,math,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache'/'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def load_run(name):
    d=ROOT/'results'/name;data=json.loads((d/'summary.json').read_text());config=json.loads((d/'config.json').read_text());assert data['complete']
    rows=list(csv.DictReader((d/'paired.csv').open()));n=config['args']['documents'];lengths=set(map(int,config['args']['lengths'].split(',')));conditions=set(x['condition'] for x in rows);assert len(rows)==n*len(lengths)*len(conditions)
    groups={}
    for r in rows:
        key=(r['document_index'],r['n']);groups.setdefault(key,[]).append(r)
    assert len(groups)==n*len(lengths) and all(len(v)==len(conditions) and len({x['prefix_sha256'] for x in v})==1 and len({x['target_id'] for x in v})==1 for v in groups.values())
    keys={(r['document_index'],r['n'],r['target_position'],r['target_id'],r['prefix_sha256']) for r in rows}
    return data,config,keys


def threshold(rows):
    # Illustrative—not a preregistered or universal equivalence threshold.
    r=sorted([x for x in rows if x['mode']=='tau'],key=lambda a:a['t']);a=next(x for x in r if x['t']==1)
    useful=[x for x in r if x['delta_nll_A_mean']<=.1];near=[x for x in r if x['predictive_tv_C_mean']<=.01];both=[x for x in useful if x['predictive_tv_C_mean']<=.01]
    return {'first_t_near_native':useful[0]['t'],'tv_at_first_near_native':useful[0]['predictive_tv_C_mean'],'last_t_near_mean':near[-1]['t'],'nll_gap_at_last_near_mean':near[-1]['delta_nll_A_mean'],'any_grid_point_both':bool(both)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',default=['distil20','gpt220']);p.add_argument('--output',default='comparison');a=p.parse_args();out=ROOT/'results'/a.output;out.mkdir(exist_ok=True)
    models={};keys=None
    for r in a.runs:
        d,c,k=load_run(r)
        if keys is None:keys=k
        else:assert keys==k,'Models not scored on identical target/prefix pairs'
        models[d['model']]=d['results']
    labels={'distil':'DistilGPT2','gpt2':'GPT-2 Small'}
    colors={'distil':'#146b93','gpt2':'#bb5438'}
    norms=['FF','FS','SF','SS'];marks={'FF':'s','FS':'^','SF':'v','SS':'D'}
    tables=['# Phase 9 normalization sensitivity and temperature sweep','', 'Results are paired sampled-target means. F/S = Frobenius/spectral; first letter input, second letter weight. Temperatures are inverse multipliers of stock logits (t=0 mean; t=1 native). Norm-specific effective multipliers vary by layer/head/document.','',
      '| Model | N | Condition | NLL | NLL−A | TV to C | TV of attention to uniform | Mean effective t | Top-1 agreement with C |', '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    thresh=['','## Temperature grid thresholds','', 'Illustrative operating-point thresholds: mean ΔNLL≤0.1 nats from A and mean predictive TV≤0.01 from C. Not predeclared statistical equivalence margins.','', '| Model | N | First t with utility within 0.1 nats | TV(C) there | Last t with TV(C)≤0.01 | ΔNLL(A) there | Both at any grid point? |','|---|---:|---:|---:|---:|---:|---|']
    collect={}
    for m,rows in models.items():
        ns=sorted(set(x['n'] for x in rows));collect[m]={}
        for n in ns:
            group=[x for x in rows if x['n']==n];index={x['condition']:x for x in group};th=threshold(group);collect[m][n]=th
            for key in ['tau_0',*norms,'tau_1']:
                r=index[key];tables.append(f"| {labels[m]} | {n} | {key} | {r['nll_mean']:.5f} | {r['delta_nll_A_mean']:.5f} | {r['predictive_tv_C_mean']:.5g} | {r['attention_tv_mean']:.5g} | {r['effective_t_mean_mean']:.5g} | {r['top1_agree_C_mean']:.1%} |")
            thresh.append(f"| {labels[m]} | {n} | {th['first_t_near_native']:g} | {th['tv_at_first_near_native']:.4g} | {th['last_t_near_mean']:g} | {th['nll_gap_at_last_near_mean']:.4g} | {'yes' if th['any_grid_point_both'] else 'no'} |")
    (out/'tables.md').write_text('\n'.join(tables+thresh)+'\n');(out/'thresholds.json').write_text(json.dumps(collect,indent=2)+'\n')
    # Focused 2x2 figure at N=256; other lengths provided in tables and raw curves.
    n=256;fig,ax=plt.subplots(2,2,figsize=(11,8.0),layout='constrained');fig.suptitle('Pretrained utility and mean emulation at N=256 (20 paired documents)',fontsize=15,fontweight='bold')
    ax1,ax2,ax3,ax4=ax.ravel()
    for m,rows in models.items():
        g=[x for x in rows if x['n']==n];ts=sorted([x for x in g if x['mode']=='tau'],key=lambda x:x['t']);t=np.array([x['t'] for x in ts]);gap=np.array([x['delta_nll_A_mean'] for x in ts]);tv=np.array([x['predictive_tv_C_mean'] for x in ts]);col=colors[m];lab=labels[m]
        ax1.plot(t,gap,'o-',color=col,label=lab,ms=4);ax2.plot(t,tv,'o-',color=col,label=lab,ms=4);ax3.plot(tv,gap,'o-',color=col,label=lab,ms=4)
        see={x['condition']:x for x in g}
        for j,k in enumerate(norms):
            x=see[k];ax3.scatter(x['predictive_tv_C_mean'],x['delta_nll_A_mean'],marker=marks[k],s=62,facecolor='white',edgecolor=col,linewidth=1.4,zorder=5)
        rr=[see[k] for k in norms];loc=np.arange(4)+(-.17 if m=='distil' and len(models)>1 else .17 if len(models)>1 else 0)
        ax4.scatter(loc,[x['effective_t_mean_mean'] for x in rr],s=65,color=col,label=lab,zorder=3)
        for xx,rrr in zip(loc,rr):ax4.text(xx,rrr['effective_t_mean_mean']*1.13,f"{rrr['effective_t_mean_mean']:.1e}",ha='center',va='bottom',fontsize=8,rotation=18)
    for panel in [ax1,ax2]:panel.set_xscale('symlog',linthresh=1e-7);panel.set_xticks([0,1e-6,1e-4,1e-2,1]);panel.set_xticklabels(['0','10⁻⁶','10⁻⁴','10⁻²','1']);panel.set_xlabel('Inverse temperature multiplier t (0 = mean, 1 = native)')
    ax1.axhline(.1,c='0.5',ls=':',lw=1,label='0.1-nat tolerance');ax1.set_ylabel('Mean NLL increase vs native (nats)');ax1.set_title('A. Utility loss');ax1.legend(fontsize=9,loc='best')
    ax2.axhline(.01,c='0.5',ls=':',lw=1);ax2.set_yscale('symlog',linthresh=1e-6);ax2.set_ylim(0,1.1);ax2.set_ylabel('Predictive TV from mean model');ax2.set_title('B. Emulation error');ax2.legend(fontsize=9,loc='best')
    ax3.set_xscale('symlog',linthresh=1e-6);ax3.set_xlim(0,1.1);ax3.set_xlabel('Predictive TV from mean model');ax3.set_ylabel('Mean NLL increase vs native (nats)');ax3.axhline(.1,c='0.5',ls=':',lw=1);ax3.axvline(.01,c='0.5',ls=':',lw=1);ax3.set_title('C. Observed tradeoff (open symbols = norm variants)');handles,labels3=ax3.get_legend_handles_labels();handles += [Line2D([0],[0],marker=marks[k],markerfacecolor='white',markeredgecolor='0.25',color='none',label=k) for k in norms];ax3.legend(handles=handles,fontsize=8,loc='center left',ncol=2)
    ax4.set_yscale('log');ax4.set_xticks(np.arange(4),norms);ax4.set_ylabel('Mean head/layer effective multiplier');ax4.set_title('D. Tight spectral norms increase effective t');ax4.legend(fontsize=9,loc='best');ax4.margins(y=.25)
    for q in ax.ravel():q.grid(alpha=.2,which='major');q.spines[['top','right']].set_visible(False)
    fig.savefig(out/'temperature_tradeoff.png',dpi=190,bbox_inches='tight');fig.savefig(out/'temperature_tradeoff.pdf',bbox_inches='tight');plt.close(fig)
    print(out/'tables.md')
if __name__=='__main__':main()
