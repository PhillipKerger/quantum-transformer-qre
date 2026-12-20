import os,sys,json,hashlib,shutil,math
from pathlib import Path
DIR=Path(__file__).resolve().parents[1]
OUT=DIR/'results';AS=DIR/'assets'
sys.path.insert(0,str(DIR.parent/'src'))
sys.path.insert(0,str(DIR.parents[1]/'pretrained_evaluation/src'))
from common import CK
os.environ.update(HF_HOME=str(DIR/'.cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_TELEMETRY='1')
import torch, transformers
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.set_num_threads(4)
CFG=json.loads((DIR/'protocol.json').read_text())
torch.manual_seed(CFG['seed'])
MODELS=CFG['models']
W='model.safetensors'
MAP={
 'pythia':('EleutherAI/pythia-160m','',W+'-2','29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270'),
 'smol':('HuggingFaceTB/SmolLM2-135M','-2',W,'80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'),
 'opt':('facebook/opt-125m','-3','pytorch_model.bin','2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9')}
CORP={'wiki':('train-00000-of-00001.parquet','e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'),
      'news':('test-00000-of-00001.parquet','04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e')}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def stage():
    src=Path(os.environ.get('QC_DOWNLOADS',Path.home()/'Downloads'))
    items=[]
    def copy(old,new,known=None):
        s=src/old;t=AS/new
        t.parent.mkdir(exist_ok=True,parents=True)
        if not t.exists():
            assert known is None or sha(s)==known,s
            with s.open('rb') as rf,t.open('xb') as wf:shutil.copyfileobj(rf,wf)
        h=sha(t)
        if known:assert h==known
        elif s.exists():assert sha(s)==h
        items.append(dict(source=old,path=new,bytes=t.stat().st_size,sha256=h,verified_upstream=bool(known)))
    for m,(name,suffix,w,h) in MAP.items():
        copy(w,m+'/'+('pytorch_model.bin' if m=='opt' else W),h)
        for stem in ['config','special_tokens_map','tokenizer_config']+([] if m=='opt' else ['tokenizer']):
            copy(stem+suffix+'.json',m+'/'+stem+'.json')
        if m=='opt':
            for f in ['vocab.json','merges.txt']:copy(f,m+'/'+f)
    for group,(file,h) in CORP.items():copy(file,group+'.parquet',h)
    if (OUT/'assets.json').exists():assert items==json.loads((OUT/'assets.json').read_text())
    else:save('assets.json',items)
def verify():
    for r in json.loads((OUT/'assets.json').read_text()):
        assert sha(AS/r['path'])==r['sha256'],r['path']
def tokenizer(m):
    return AutoTokenizer.from_pretrained(AS/m,local_files_only=True,trust_remote_code=False,use_fast=True)
def model(m):
    assert sha(AS/m/('pytorch_model.bin' if m=='opt' else W))==MAP[m][3]
    a,info=AutoModelForCausalLM.from_pretrained(AS/m,local_files_only=True,trust_remote_code=False,use_safetensors=m!='opt',
              weights_only=True,attn_implementation='eager',torch_dtype=torch.float32,output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys','mismatched_keys','error_msgs','unexpected_keys')),info
    return a.eval()
if __name__=='__main__':
    stage();checks=[]
    with torch.inference_mode():
        for m in MODELS:
            tok=tokenizer(m);a=model(m)
            ids=tok.encode('The quick brown fox jumps over the lazy',add_special_tokens=False)
            log=a(torch.tensor([ids]),use_cache=False).logits[0,-1]
            assert torch.isfinite(log).all() and max(tok.get_vocab().values())<log.shape[0]
            r=dict(model=m,repo=MAP[m][0],arch=a.config.model_type,tokenizer=type(tok).__name__,params=sum(p.numel() for p in a.parameters()),layers=a.config.num_hidden_layers,
                   heads=a.config.num_attention_heads,kv_heads=getattr(a.config,'num_key_value_heads',a.config.num_attention_heads),
                   vocab=log.numel(),tokenizer_size=len(tok),top=tok.decode([int(log.argmax())]),torch=torch.__version__,transformers=transformers.__version__)
            checks.append(r);print(r,flush=True);del a
    save('smoke.json',checks)
