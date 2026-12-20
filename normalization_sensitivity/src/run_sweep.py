"""Offline matched-document normalization & inverse-temperature sensitivity study."""
from __future__ import annotations
import os,sys,math,json,csv,argparse,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];PH8=ROOT.parent/'pretrained_evaluation'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_TELEMETRY='1')
os.environ.setdefault('HF_HOME',str(ROOT/'.cache'/'huggingface'))
import torch,numpy as np,pyarrow.parquet as pq
from transformers import AutoModelForCausalLM,AutoTokenizer,__version__ as hf_version
from sensitivity_adapter import SensitivityGPT2,NORM_MODES,GUARD
sys.path.insert(0,str(PH8/'src'))
from experiment_data import parse_articles,input_hash


def file_sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(4*1024**2):h.update(b)
    return h.hexdigest()


def validate_assets(kind):
    manifest=json.loads((PH8/'assets/asset_manifest.json').read_text());dataset=PH8/manifest['data_file'];dr=next(x for x in manifest['files'] if x['path']==manifest['data_file'])
    assert file_sha(dataset)==dr['sha256']
    if kind=='distil':
        base=PH8;m=manifest
    else:
        base=ROOT;m=json.loads((ROOT/'assets/gpt2_manifest.json').read_text())
    for rec in m['files']:
        f=base/rec['path'];assert f.stat().st_size==rec['bytes'] and file_sha(f)==rec['sha256'],f
    return base/m['model_dir'],m,dataset,manifest['data_revision']


def pair_metrics(log,ref):
    a=log.double().log_softmax(dim=-1);b=ref.double().log_softmax(dim=-1);pa=a.exp();pb=b.exp()
    return {'tv':.5*(pa-pb).abs().sum(dim=-1),'kl':(pb*(b-a)).sum(dim=-1),'top1_agree':(a.argmax(dim=-1)==b.argmax(dim=-1)).int()}


def layer_agg(recs,key):
    return torch.cat([r[key] for r in recs],dim=1)


def write_csv(path,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r));
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)


def ci(x,seed=20261219):
    x=np.asarray(x);rng=np.random.default_rng(seed);means=x[rng.integers(len(x),size=(3000,len(x)))].mean(axis=1)
    return [float(y) for y in np.quantile(means,[.025,.975])]


def summarize(rows):
    result=[]
    for key in sorted(set((x['n'],x['condition']) for x in rows)):
        g=[x for x in rows if (x['n'],x['condition'])==key];out={'n':key[0],'condition':key[1],'mode':g[0]['mode'],'t':g[0]['t'],'documents':len(g)}
        for k in ['nll','delta_nll_A','delta_nll_C','correct','predictive_tv_A','predictive_tv_C','predictive_kl_A','predictive_kl_C','top1_agree_A','top1_agree_C','attention_tv','raw_mean_error_l2','effective_t_mean','effective_t_min','effective_t_max','max_abs_score','score_row_l2','hidden_rel_l2_C']:
            out[k+'_mean']=float(np.mean([r[k] for r in g]))
        for k in ['effective_t_min','effective_t_max','max_abs_score','score_row_l2','predictive_tv_C']:
            out[k+'_max']=float(np.max([r[k] for r in g]));out[k+'_min']=float(np.min([r[k] for r in g]))
        out['delta_nll_A_ci']=ci([r['delta_nll_A'] for r in g]);out['delta_nll_C_ci']=ci([r['delta_nll_C'] for r in g]);out['sampled_target_ppl']=math.exp(out['nll_mean'])
        if out['mode'] in NORM_MODES:
            for k in ['alpha_s_sq_mean','alpha_w_sq_mean','denom_mean']:
                out[k]=float(np.mean([r[k] for r in g]))
        result.append(out)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['distil','gpt2'],required=True);p.add_argument('--documents',type=int,default=20);p.add_argument('--lengths',default='64,256,512');p.add_argument('--grid',default='0,0.0000001,0.000001,0.00001,0.0001,0.001,0.003,0.01,0.03,0.1,0.2,0.35,0.5,0.65,0.8,1');p.add_argument('--batch',type=int,default=4);p.add_argument('--threads',type=int,default=4);p.add_argument('--run-name',required=True);a=p.parse_args()
    lens=sorted(set(map(int,a.lengths.split(','))));grid=sorted(set(map(float,a.grid.split(','))));assert grid[0]==0 and grid[-1]==1 and 1<=a.documents<=20 and a.batch>=1 and lens[0]>=1
    if not a.run_name.replace('-','').replace('_','').isalnum():raise ValueError('invalid run dir')
    out=ROOT/'results'/a.run_name;out.mkdir(exist_ok=False)
    torch.set_num_threads(a.threads);torch.manual_seed(20261219)
    path,manifest,data,revision=validate_assets(a.model);print('verified assets',a.model,flush=True)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,use_safetensors=True,trust_remote_code=False,attn_implementation='eager',torch_dtype=torch.float32).eval();tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    anchors=json.loads((PH8/'results/pilot20/anchors.json').read_text())[:a.documents];docs=parse_articles(pq.read_table(data,columns=['text'])['text'].to_pylist())
    for d in anchors:
        title,text=docs[d['document_index']];tokens=tok.encode(text,add_special_tokens=False,verbose=False);pos=d['target_position'];assert title==d['title'] and tokens[pos]==d['target'] and tokens[pos-len(d['ids']):pos]==d['ids'],('tokenizer/target mismatch',d['document_index'])
    assert lens[-1]<=min(len(anchors[0]['ids']),model.config.n_positions)
    adapter=SensitivityGPT2(model)
    # A gate: all logits at short prefixes, and last logits for maximum evaluated length.
    parity=[]
    with torch.inference_mode():
        for n in sorted(set([1,min(17,lens[-1]),min(64,lens[-1]),max(lens)])):
            ids=torch.tensor([anchors[0]['ids'][-n:]])
            ref=model.lm_head(model.transformer(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[:,-1,:]);got=adapter.forward(ids,t=1.,diagnostics=False)[0]
            diff=float((ref-got).abs().max());ok=bool(torch.allclose(ref,got,atol=3e-4,rtol=3e-5) and torch.equal(ref.argmax(-1),got.argmax(-1)));parity.append({'n':n,'last_logit_max_abs':diff,'passed':ok});assert ok,('A parity',n,diff)
    print('stock A parity:',parity,flush=True)
    (out/'config.json').write_text(json.dumps({'args':vars(a),'checkpoint':manifest,'dataset_sha256':file_sha(data),'dataset_revision':revision,'anchor_source':'pretrained_evaluation/results/pilot20/anchors.json','anchor_source_sha256':file_sha(PH8/'results/pilot20/anchors.json'),'anchors_verified_with_this_tokenizer':True,'norm_guard':GUARD,'torch':torch.__version__,'transformers':hf_version,'device':'cpu','model_heads':model.config.n_head,'model_layers':model.config.n_layer,'scope':'frozen pre-LN GPT2 diagnostic, not a faithful quantum circuit','stock_parity':parity},indent=2)+'\n')
    rows=[];headrows=[];start=time.monotonic();counter=0;total=len(lens)*math.ceil(len(anchors)/a.batch)
    def label(t):return f'tau_{t:g}'
    for n in lens:
        for off in range(0,len(anchors),a.batch):
            batch=anchors[off:off+a.batch];ids=torch.tensor([x['ids'][-n:] for x in batch]);targets=torch.tensor([x['target'] for x in batch]);idx=torch.arange(len(batch))
            refs={t:adapter.forward(ids,t=t) for t in (0.,1.)};a_logits,a_h,_=refs[1.];c_logits,c_h,_=refs[0.]
            a_nll=-a_logits.double().log_softmax(dim=-1)[idx,targets];c_nll=-c_logits.double().log_softmax(dim=-1)[idx,targets]
            configs=[('tau',t,label(t)) for t in grid]+[(m,None,m) for m in NORM_MODES]
            for mode,t,name in configs:
                log,hidden,recs=refs[t] if mode=='tau' and t in refs else adapter.forward(ids,mode=mode,t=t if t is not None else 1.)
                nll=-log.double().log_softmax(dim=-1)[idx,targets];pa=pair_metrics(log,a_logits);pc=pair_metrics(log,c_logits)
                hdiff=(hidden.double()-c_h.double()).norm(dim=-1)/c_h.double().norm(dim=-1).clamp_min(1e-30)
                tv=layer_agg(recs,'attention_tv');raw=layer_agg(recs,'raw_mean_error_l2');eff=layer_agg(recs,'effective_t');score=layer_agg(recs,'max_abs_score');l2=layer_agg(recs,'score_row_l2')
                for i,d in enumerate(batch):
                    row={'document_index':d['document_index'],'target_position':d['target_position'],'target_id':d['target'],'prefix_sha256':input_hash(d['ids'][-n:]),'n':n,'condition':name,'mode':mode,'t':t,'nll':float(nll[i]),'delta_nll_A':float(nll[i]-a_nll[i]),'delta_nll_C':float(nll[i]-c_nll[i]),'correct':int(log[i].argmax()==targets[i]),'predictive_tv_A':float(pa['tv'][i]),'predictive_tv_C':float(pc['tv'][i]),'predictive_kl_A':float(pa['kl'][i]),'predictive_kl_C':float(pc['kl'][i]),'top1_agree_A':int(pa['top1_agree'][i]),'top1_agree_C':int(pc['top1_agree'][i]),'attention_tv':float(tv[i].mean()),'raw_mean_error_l2':float(raw[i].mean()),'effective_t_mean':float(eff[i].mean()),'effective_t_min':float(eff[i].min()),'effective_t_max':float(eff[i].max()),'max_abs_score':float(score[i].max()),'score_row_l2':float(l2[i].max()),'hidden_rel_l2_C':float(hdiff[i])}
                    if mode in NORM_MODES:
                        for k,field in [('alpha_s_sq','alpha_s_sq_mean'),('alpha_w_sq','alpha_w_sq_mean'),('denominator','denom_mean')]:row[field]=float(layer_agg(recs,k)[i].mean())
                    rows.append(row)
                    if mode in NORM_MODES:
                        for rec in recs:
                            for h in range(model.config.n_head):headrows.append({'document_index':d['document_index'],'n':n,'condition':name,'layer':rec['layer'],'head':h,**{k:float(v[i,h]) for k,v in rec.items() if k!='layer'}})
            counter+=1;print(f'{a.model} batch {counter}/{total} N={n} docs={off+len(batch)}/{len(anchors)} elapsed={time.monotonic()-start:.1f}s',flush=True);write_csv(out/'paired.csv',rows)
    write_csv(out/'norm_head_diagnostics.csv',headrows)
    summary=summarize(rows);(out/'summary.json').write_text(json.dumps({'model':a.model,'elapsed_s':time.monotonic()-start,'complete':True,'results':summary},indent=2)+'\n')
    print(f'Complete: {len(rows)} paired rows, {len(headrows)} norm head diagnostics',flush=True)
if __name__=='__main__':main()
