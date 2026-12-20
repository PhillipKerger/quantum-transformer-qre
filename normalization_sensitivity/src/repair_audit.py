"""Evaluate centered-logit norm at first useful grid multiplier; row-shift invariant.
||row-centered score row||<=1 is necessary for a score matrix of norm <=1.
Failure rules out that particular unit-scale score contract, not all quantum algorithms.
"""
import os,argparse,json,csv,sys,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch
from transformers import AutoModelForCausalLM
from run_sweep import validate_assets,write_csv
from sensitivity_adapter import SensitivityGPT2

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();d=ROOT/'results'/a.run;summary=json.loads((d/'summary.json').read_text());cfg=json.loads((d/'config.json').read_text())
    torch.set_num_threads(cfg['args']['threads']);path,*_=validate_assets(summary['model']);m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,use_safetensors=True,trust_remote_code=False,attn_implementation='eager',torch_dtype=torch.float32).eval();model=SensitivityGPT2(m)
    anchors=json.loads((ROOT.parent/'pretrained_evaluation/results/pilot20/anchors.json').read_text())[:cfg['args']['documents']];ls=[]
    for n in sorted(set(x['n'] for x in summary['results'])):
        ts=sorted([x for x in summary['results'] if x['n']==n and x['mode']=='tau'],key=lambda x:x['t']);first=next(x['t'] for x in ts if x['delta_nll_A_mean']<=.1)
        for mode,t in [('SS',1.),('tau',first)]:
            for pos in range(0,len(anchors),4):
                batch=anchors[pos:pos+4];ids=torch.tensor([x['ids'][-n:] for x in batch]);_,_,head=model.forward(ids,mode=mode,t=t)
                for i,doc in enumerate(batch):
                    for rec in head:
                        for h in range(m.config.n_head):ls.append({'n':n,'document_index':doc['document_index'],'condition':mode,'t':t if mode=='tau' else None,'layer':rec['layer'],'head':h,'centered_row_l2':float(rec['centered_score_row_l2'][i,h]),'attention_tv':float(rec['attention_tv'][i,h])})
    write_csv(d/'repair_audit.csv',ls);out=[]
    for n,mode in sorted(set((x['n'],x['condition']) for x in ls)):
        g=[x for x in ls if x['n']==n and x['condition']==mode];out.append({'n':n,'condition':mode,'t':g[0]['t'],'head_observations':len(g),'fraction_centered_row_norm_gt_1':sum(x['centered_row_l2']>1.00001 for x in g)/len(g),'max_centered_norm':max(x['centered_row_l2'] for x in g),'mean_centered_norm':statistics.mean(x['centered_row_l2'] for x in g),'mean_attention_tv':statistics.mean(x['attention_tv'] for x in g)})
    (d/'repair_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
