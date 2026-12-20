"""Run a synthetic paired three-mode study; output reproducible tables and raw rows."""
from pathlib import Path
import csv,json,math,platform,sys
import numpy as np
from evaluation import ln, random_layer,run_paired,retrieval_episode

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
SEED=20261219
LENGTHS=(16,64,256,1024)
REPS=6
EPISODES=128
D=32
LAYERS=3


def mean(xs):return float(np.mean(xs))
def maximum(xs):return float(np.max(xs))
def minimum(xs):return float(np.min(xs))


def flatten(d):
    return {f'{k}_{kk}':vv for k,v in d.items() if isinstance(v,dict) for kk,vv in v.items()}|{k:v for k,v in d.items() if not isinstance(v,dict)}


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    rng=np.random.default_rng(SEED);rows=[];retrieval=[]
    for rep in range(REPS):
        # Same weights and nested input streams across sequence lengths in a replicate.
        layers=[random_layer(rng,D) for _ in range(LAYERS)]
        emb=ln(rng.normal(size=(64,D)))[0];unembed=8*emb.T
        s=emb[rng.integers(len(emb),size=max(LENGTHS))]
        for n in LENGTHS:
            for causal in (True,False):
                rr,_=run_paired(s[:n],layers,unembed,causal)
                rows.extend([{'rep':rep,**r} for r in rr])
        print(f'paired multilayer replicate {rep+1}/{REPS}',flush=True)
    for n in (*LENGTHS,2048):
        for ep in range(EPISODES):
            episode_seed=int(rng.integers(2**63-1))
            for opposite in (.5,.75):
                # Same random keys/labels/positions/uniform draws for both conditions.
                retrieval.append({'episode':ep,'episode_seed':episode_seed,**retrieval_episode(np.random.default_rng(episode_seed),n,opposite_probability=opposite)})
        print(f'retrieval N={n}: {EPISODES} paired episodes per condition',flush=True)
    write_csv(OUT/'layerwise.csv',[flatten(r) for r in rows]);write_csv(OUT/'retrieval.csv',retrieval)
    (OUT/'layerwise.json').write_text(json.dumps(rows,indent=2)+'\n')
    summary={'seed':SEED,'python':sys.version.split()[0],'numpy':np.__version__,'machine':platform.machine(),
             'repeats':REPS,'layers':LAYERS,'random_model_d':D,'lengths':list(LENGTHS),'retrieval_episodes_per_length_per_condition':EPISODES,'retrieval_conditions':[.5,.75],
             'random_model_results':[],'retrieval_results':[],'scope':'synthetic; no pretrained checkpoint, task-specific toy only'}
    for causal in (True,False):
        for n in LENGTHS:
            for layer in range(1,LAYERS+1):
                group=[x for x in rows if x['causal']==causal and x['n']==n and x['layer']==layer]
                summary['random_model_results'].append({'causal':causal,'n':n,'layer':layer,'reps':len(group),
                      'guo_tv_mean':mean([r['guo_tv']['mean'] for r in group]),'guo_tv_max':maximum([r['guo_tv']['max'] for r in group]),
                      'standard_tv_same_input_mean':mean([r['standard_tv_same_B_input']['mean'] for r in group]),
                      'raw_BC_fixed_l2_mean':mean([r['raw_BC_fixed_l2']['mean'] for r in group]),
                      'raw_AB_fixed_l2_mean':mean([r['raw_AB_fixed_l2']['mean'] for r in group]),
                      'B_gamma1_min':minimum([r['B_gamma1']['min'] for r in group]),'B_gamma2_min':minimum([r['B_gamma2']['min'] for r in group]),
                      'certified_fraction':mean([r['certified_fraction'] for r in group]),
                      'BC_hidden_l2_mean':mean([r['BC_hidden_l2']['mean'] for r in group]),'BC_hidden_l2_max':maximum([r['BC_hidden_l2']['max'] for r in group]),
                      'BC_hidden_fidelity_min':minimum([r['BC_hidden_state_fidelity']['min'] for r in group]),
                      'AB_hidden_l2_mean':mean([r['AB_hidden_l2']['mean'] for r in group]),
                      'BC_predictive_tv_mean':mean([r['BC_predictive_tv']['mean'] for r in group]),
                      'AB_predictive_tv_mean':mean([r['AB_predictive_tv']['mean'] for r in group]),
                      'BC_predictive_tv_last':mean([r['BC_predictive_tv']['last'] for r in group]),
                      'BC_argmax_agreement':mean([r['BC_argmax_agreement'] for r in group]),
                      'AB_argmax_agreement':mean([r['AB_argmax_agreement'] for r in group]),
                })
    for n in (*LENGTHS,2048):
      for opposite in (.5,.75):
        group=[r for r in retrieval if r['n']==n and r['opposite_probability']==opposite]
        row={'n':n,'opposite_probability':opposite,'episodes':len(group),'guo_tv_mean':mean([r['guo_tv'] for r in group]),'standard_tv_mean':mean([r['standard_tv'] for r in group]),
             'raw_BC_l2_mean':mean([r['raw_BC_l2'] for r in group]),'BC_predictive_tv_mean':mean([r['BC_predictive_tv'] for r in group]),
             'AB_predictive_tv_mean':mean([r['AB_predictive_tv'] for r in group])}
        for m in 'ABC':
            row[m+'_accuracy']=mean([r[m+'_correct'] for r in group]);row[m+'_nll']=mean([r[m+'_nll'] for r in group]);row[m+'_exp_nll']=math.exp(row[m+'_nll'])
        summary['retrieval_results'].append(row)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    md=['# Controlled A/B/C evaluation — generated results','',f'Seed {SEED}; {REPS} paired random-model replicates, {LAYERS} layers, d={D}, both causal and full masks; {EPISODES} paired retrieval episodes per length per condition. Synthetic only.',
        '', '## Random multilayer diagnostic (final layer, causal)','',
        '| N | A TV vs uniform (same B input) | B TV | B/C fixed attention L2 | B/C rollout hidden L2 | A/B rollout hidden L2 | B/C predictive TV | A/B predictive TV | B/C argmax agreement |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['random_model_results']:
        if r['causal'] and r['layer']==LAYERS:
            md.append(f"| {r['n']} | {r['standard_tv_same_input_mean']:.4g} | {r['guo_tv_mean']:.4g} | {r['raw_BC_fixed_l2_mean']:.4g} | {r['BC_hidden_l2_mean']:.4g} | {r['AB_hidden_l2_mean']:.4g} | {r['BC_predictive_tv_mean']:.4g} | {r['AB_predictive_tv_mean']:.4g} | {r['BC_argmax_agreement']:.2%} |")
    md+=['','## Normalization and certificate checks (all random-model layers/masks)','',
        f"- Fixed-input certified fraction (minimum across configurations): {min(r['certified_fraction'] for r in summary['random_model_results']):.2%}.",
        f"- Smallest B centered norm: first LN {min(r['B_gamma1_min'] for r in summary['random_model_results']):.6g}; second LN {min(r['B_gamma2_min'] for r in summary['random_model_results']):.6g}.",
        f"- Largest B/C rollout hidden L2 across all runs: {max(r['BC_hidden_l2_max'] for r in summary['random_model_results']):.6g}.",
        '', '## Labeled associative-retrieval stress task (hand-designed; not a language model)','',
        '| N | Opposite distractor probability | A accuracy | B accuracy | C accuracy | A NLL | B NLL | C NLL | B/C predictive TV |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['retrieval_results']:
        md.append(f"| {r['n']} | {r['opposite_probability']:.0%} | {r['A_accuracy']:.1%} | {r['B_accuracy']:.1%} | {r['C_accuracy']:.1%} | {r['A_nll']:.4f} | {r['B_nll']:.4f} | {r['C_nll']:.4f} | {r['BC_predictive_tv_mean']:.4g} |")
    md+=['','NLL is binary retrieval-label log loss, not LM perplexity. A/B/C share all matrices and inputs; the deliberately favorable-to-content retrieval task is a counterexample to treating the scaled model as an equivalent substitute for standard attention. In random models, argmax agreement has no real-world accuracy interpretation.','']
    (OUT/'evaluation_tables.md').write_text('\n'.join(md));print('\n'.join(md))

if __name__=='__main__':main()
