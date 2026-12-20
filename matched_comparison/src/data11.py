from common import *
os.environ['HF_HOME']=str(ROOT/'.cache')
from run_sweep import validate_assets,file_sha
from experiment_data import parse_articles,choose_anchors,input_hash
from sensitivity_adapter import SensitivityGPT2
import torch,numpy as np,pyarrow.parquet as pq
from transformers import AutoModelForCausalLM,AutoTokenizer
def load(kind):
    torch.set_num_threads(4)
    torch.manual_seed(CFG['seed'])
    path,m,corpus,rev=validate_assets(kind)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    articles=parse_articles(pq.read_table(corpus,columns=['text'])['text'].to_pylist())
    docs=[(h,tok.encode(x,verbose=False,add_special_tokens=False)) for h,x in articles]
    old=json.loads((CK/'results/anchors.json').read_text())
    used={a['doc'] for a in old}
    assert len(used)==len(old)==40
    remaining=[(h,x if i not in used else []) for i,(h,x) in enumerate(docs)]
    n=sum(len(x)>1024 for _,x in remaining)
    more,_=choose_anchors(remaining,1024,n,CFG['seed'])
    new=[dict(doc=a['document_index'],position=a['target_position'],target=a['target'],prefix_sha256=input_hash(a['ids'][-N:])) for a in more]
    allmeta=[];batches={}
    for split,g in [('design',old[:20]),('validation',old[20:]),('test',new)]:
        rows=[]
        for a in g:
            h,x=docs[a['doc']];pos=a['position'];ids=x[pos-N:pos]
            assert len(ids)==N and input_hash(ids)==a['prefix_sha256'] and x[pos]==a['target']
            allmeta.append(dict(split=split,**a))
            rows.append((a['doc'],ids,a['target']))
        batches[split]=rows
    assert len(set(a['doc'] for a in allmeta))==len(allmeta)
    if (OUT/'anchors.json').exists():assert allmeta==read('anchors.json')
    else:save('anchors.json',allmeta)
    print(kind,'articles',len(docs),'splits',list(map(len,batches.values())),flush=True)
    save('source_'+kind+'.json',dict(corpus_sha256=file_sha(corpus),revision=m.get('revision') or m['model_revision'],dataset_revision=rev,torch=torch.__version__,seed=CFG['seed']))
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,use_safetensors=True,trust_remote_code=False,attn_implementation='eager',torch_dtype=torch.float32).eval()
    assert model.config.n_embd==768 and model.config.n_head==12 and model.config.vocab_size==50257
    return model,batches
