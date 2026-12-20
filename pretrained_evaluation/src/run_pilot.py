"""Offline pretrained A/B/C pilot. Every target is scored in its own prefix.
All files in a fresh results run directory. No network calls.
"""
from __future__ import annotations
import argparse,csv,json,hashlib,math,os,sys,time,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
os.environ.setdefault('HF_HOME',str(ROOT/'.cache'/'huggingface'))
import torch,numpy as np,pyarrow.parquet as pq
from transformers import AutoModelForCausalLM,AutoTokenizer,__version__ as hf_version
from gpt2_adapter import FrozenGPT2
from experiment_data import parse_articles,choose_anchors,input_hash
from download_assets import digest


def read_assets():
    p=ROOT/'assets'/'asset_manifest.json'
    if not p.exists():raise RuntimeError('Run setup_and_download.sh first')
    m=json.loads(p.read_text())
    for rec in m['files']:
        if digest(ROOT/rec['path'])!=rec:raise RuntimeError(f"Asset bytes changed: {rec['path']}")
    return m


def distribution_metrics(logit1,logit2):
    x=logit1.double().log_softmax(dim=-1);y=logit2.double().log_softmax(dim=-1)
    p=x.exp();q=y.exp()
    return {'tv':float(.5*(p-q).abs().sum()),'kl':float((p*(x-y)).sum()),'logit_l2':float((logit1-logit2).norm()),
            'top1_agree':int(logit1.argmax()==logit2.argmax()),'top10_overlap':len(set(logit1.topk(10).indices.tolist())&set(logit2.topk(10).indices.tolist()))/10}


def state_metrics(a,b):
    a=a.double();b=b.double(); l2=(a-b).norm(); denom=a.norm().clamp_min(1e-30)
    cos=torch.nn.functional.cosine_similarity(a,b,dim=0).clamp(-1,1)
    return {'l2':float(l2),'relative_l2':float(l2/denom),'cosine_error':float(1-cos)}


def csv_write(path,rows):
    if not rows:return
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)


def bootstrap_diff(x,seed=20261219):
    x=np.asarray(x,dtype=float);r=np.random.default_rng(seed)
    if len(x)<2:return [None,None]
    means=x[r.integers(len(x),size=(2000,len(x)))].mean(axis=1)
    return [float(v) for v in np.percentile(means,[2.5,97.5])]


def summarize(rows,lengths):
    result=[]
    for n in lengths:
        g=[r for r in rows if r['n']==n];d={'n':n,'documents':len(g)}
        for m in 'ABC':
            x=np.array([r[f'{m}_nll'] for r in g]);d[f'{m}_mean_nll']=float(x.mean());d[f'{m}_sampled_target_ppl']=math.exp(d[f'{m}_mean_nll']);d[f'{m}_top1_accuracy']=float(np.mean([r[f'{m}_correct'] for r in g]));
        for label in ['AB','BC','AC']:
            a,b=label;delta=[r[f'{b}_nll']-r[f'{a}_nll'] for r in g]
            d[f'{label}_delta_nll']=float(np.mean(delta));d[f'{label}_delta_nll_bootstrap_ci_exploratory']=bootstrap_diff(delta)
            for k in ['tv','kl','top1_agree','top10_overlap','hidden_relative_l2','hidden_cosine_error']:
                d[f'{label}_{k}_mean']=float(np.mean([r[f'{label}_{k}'] for r in g]))
        d['A_attention_tv_last_mean']=float(np.mean([r['A_attention_tv_last_mean'] for r in g]));d['B_attention_tv_last_mean']=float(np.mean([r['B_attention_tv_last_mean'] for r in g]));d['B_raw_minus_mean_last_l2_mean']=float(np.mean([r['B_raw_minus_mean_last_l2_mean'] for r in g]));result.append(d)
    return result


def write_table(out,summary):
    lines=['# Pretrained frozen-checkpoint intervention: pilot results','', 'Perplexity below is exp(mean NLL on one paired held-out target per sampled document), **not** full-corpus WikiText perplexity. Headwise Frobenius scaling unless specified in run metadata.','',
           '| N | Docs | A NLL | B NLL | C NLL | A sampled PPL | B sampled PPL | C sampled PPL | B−A NLL | C−B NLL | A/B predictive TV | B/C predictive TV | B/C top-1 agreement |',
           '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:lines.append('| '+ ' | '.join([str(s['n']),str(s['documents'])]+[f"{s[k]:.5g}" for k in ('A_mean_nll','B_mean_nll','C_mean_nll','A_sampled_target_ppl','B_sampled_target_ppl','C_sampled_target_ppl','AB_delta_nll','BC_delta_nll','AB_tv_mean','BC_tv_mean','BC_top1_agree_mean')])+' |')
    lines+=['','No independent claims about quantum hardware, speed, entire language-model perplexity, or retrained architecture quality follow from this frozen-checkpoint diagnostic.']
    (out/'tables.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--documents',type=int,default=4);p.add_argument('--lengths',default='64,128,256');p.add_argument('--seed',type=int,default=20261219);p.add_argument('--threads',type=int,default=4);p.add_argument('--scale',choices=['headwise','shared'],default='headwise');p.add_argument('--run-name',default='smoke');a=p.parse_args()
    lengths=sorted(set(map(int,a.lengths.split(','))));assert lengths[0]>=1
    if not a.run_name.replace('_','').replace('-','').isalnum():raise ValueError('invalid run name')
    out=ROOT/'results'/a.run_name;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    print('Verifying local model and dataset SHA-256...',flush=True);assets=read_assets()
    model_path=ROOT/assets['model_dir'];tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,use_safetensors=True,trust_remote_code=False,attn_implementation='eager',torch_dtype=torch.float32).eval()
    if lengths[-1]>model.config.n_positions:raise ValueError('context too long')
    adapter=FrozenGPT2(model,a.scale)
    doc_lines=pq.read_table(ROOT/assets['data_file'],columns=['text'])['text'].to_pylist();docs=parse_articles(doc_lines)
    tokenized=[(title,tok.encode(text,add_special_tokens=False,verbose=False)) for title,text in docs]
    anchors,eligible=choose_anchors(tokenized,lengths[-1],a.documents,a.seed)
    (out/'anchors.json').write_text(json.dumps([dict(x,ids=x['ids']) for x in anchors],indent=2)+'\n')
    (out/'config.json').write_text(json.dumps({'scope':'pretrained GPT2 pre-LN frozen weights diagnostic; not Guo circuit and not full corpus PPL','args':vars(a),'lengths':lengths,'parsed_documents':len(docs),'eligible_documents':eligible,'model':assets,'torch':torch.__version__,'transformers':hf_version,'numpy':np.__version__,'device':'cpu','dtype':'float32','python':sys.version,'platform':platform.platform()},indent=2)+'\n')
    par=[]
    for n in sorted(set([1,min(17,lengths[-1]),min(64,lengths[-1]),min(256,lengths[-1])])):
        ids=torch.tensor([anchors[0]['ids'][-n:]],dtype=torch.long);r=adapter.validate_parity(ids);par.append(dict(n=n,**r));print('A parity',n,r['max_abs'],r['passed'],flush=True)
    (out/'baseline_parity.json').write_text(json.dumps(par,indent=2)+'\n')
    if not all(r['passed'] and r['top1_equal'] for r in par):raise RuntimeError('A failed stock model parity; no A/B/C results')
    rows=[];heads=[];layers=[];total=len(anchors)*len(lengths)
    start=time.monotonic()
    for doc in anchors:
        for n in lengths:
            ids=doc['ids'][-n:];target=doc['target'];t=torch.tensor([ids],dtype=torch.long)
            y={m:adapter.forward(t,m,diagnostics=True) for m in 'ABC'}
            row={'document_index':doc['document_index'],'title':doc['title'],'target_position':doc['target_position'],'n':n,'target_id':target,'prefix_sha256':input_hash(ids)}
            for m in 'ABC':
                log=y[m]['logits'][0];row[f'{m}_nll']=float(-log.double().log_softmax(dim=-1)[target]);row[f'{m}_correct']=int(log.argmax()==target);row[f'{m}_argmax']=int(log.argmax());
                if m!='C':
                    for k in ['attention_tv_last','raw_minus_mean_last_l2']:
                        row[f'{m}_{k}_mean']=float(torch.cat([d[k].reshape(-1) for d in y[m]['head_rows']]).mean())
                    for li,hh in enumerate(y[m]['head_rows']):
                        for h in range(model.config.n_head):heads.append({'document_index':doc['document_index'],'n':n,'mode':m,'layer':li,'head':h,**{k:float(v[0,h]) for k,v in hh.items()}})
                for li,ll in enumerate(y[m]['layer_rows']):layers.append({'document_index':doc['document_index'],'n':n,'mode':m,'layer':li,**{k:float(v[0]) for k,v in ll.items() if k!='layer'}})
            for label in ['AB','BC','AC']:
                l,r=label
                for k,v in distribution_metrics(y[l]['logits'][0],y[r]['logits'][0]).items():row[f'{label}_{k}']=v
                for k,v in state_metrics(y[l]['final_hidden'][0],y[r]['final_hidden'][0]).items():row[f'{label}_hidden_{k}']=v
                for li,(st1,st2) in enumerate(zip(y[l]['layer_states'],y[r]['layer_states'])):layers.append({'document_index':doc['document_index'],'n':n,'mode':label,'layer':li,**state_metrics(st1[0],st2[0])})
            rows.append(row);print(f"{len(rows)}/{total} document {doc['document_index']} N={n} NLL A/B/C={row['A_nll']:.3f}/{row['B_nll']:.3f}/{row['C_nll']:.3f} B-C TV={row['BC_tv']:.5f}",flush=True)
            csv_write(out/'paired_targets.csv',rows)
    csv_write(out/'head_diagnostics.csv',heads);csv_write(out/'layer_diagnostics.csv',layers)
    summary=summarize(rows,lengths);(out/'summary.json').write_text(json.dumps({'elapsed_s':time.monotonic()-start,'complete':True,'results':summary},indent=2)+'\n');write_table(out,summary)
    print((out/'tables.md').read_text(),flush=True)
if __name__=='__main__':main()
