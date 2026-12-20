"""Prepare a separate pinned GPT-2 Small checkpoint; never overwrite DistilGPT2."""
from pathlib import Path
import hashlib,json,os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT/'.cache'/'huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('HF_HUB_DISABLE_XET','1')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(4*1024**2):h.update(b)
    return {'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':h.hexdigest()}


def main():
    from huggingface_hub import HfApi,snapshot_download
    model='openai-community/gpt2'; manifest=ROOT/'assets'/'gpt2_manifest.json';folder=ROOT/'assets'/'gpt2'
    existing=json.loads(manifest.read_text()) if manifest.exists() else None
    revision=existing['revision'] if existing else HfApi().model_info(model,revision='main').sha
    if not revision:raise RuntimeError('Cannot resolve immutable model revision')
    names=['config.json','generation_config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json']
    print('Downloading GPT-2 Small revision:',revision,flush=True)
    snapshot_download(model,revision=revision,local_dir=folder,allow_patterns=names)
    for name in ['config.json','model.safetensors','tokenizer.json','vocab.json','merges.txt']:
        if not (folder/name).is_file():raise RuntimeError(f'Missing {name}')
    info={'model_id':model,'revision':revision,'model_dir':'assets/gpt2','files':[sha(folder/name) for name in names if (folder/name).is_file()]}
    if existing and info!=existing:raise RuntimeError('Mismatch with existing pinned manifest')
    manifest.write_text(json.dumps(info,indent=2)+'\n');print('Checkpoint ready:',manifest,flush=True)
if __name__=='__main__':main()
