"""Download pinned safetensors checkpoint and a test-only dataset, record sha256.
Requires network only on first preparation; never load pickle weights or remote code.
"""
import argparse,hashlib,json,os,platform,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT/'.cache'/'huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('HF_HUB_DISABLE_XET','1')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(4*1024**2):h.update(b)
    return {'path':str(path.relative_to(ROOT)), 'bytes':path.stat().st_size,'sha256':h.hexdigest()}

def main():
    from huggingface_hub import HfApi,snapshot_download,hf_hub_download
    p=argparse.ArgumentParser();p.add_argument('--model',default='distilbert/distilgpt2',choices=['distilbert/distilgpt2','openai-community/gpt2']);p.add_argument('--model-revision');p.add_argument('--data-revision');a=p.parse_args()
    api=HfApi();dataset='Salesforce/wikitext'; filename='wikitext-2-raw-v1/test-00000-of-00001.parquet'
    manifest_path=ROOT/'assets'/'asset_manifest.json'
    if manifest_path.exists():
        existing=json.loads(manifest_path.read_text())
        if existing['model_id'] != a.model:raise SystemExit('Existing asset manifest identifies a different checkpoint; use a separate experiment directory.')
        if a.model_revision and a.model_revision != existing['model_revision']:raise SystemExit('Refusing to change an existing pinned model revision.')
        if a.data_revision and a.data_revision != existing['data_revision']:raise SystemExit('Refusing to change an existing pinned dataset revision.')
        a.model_revision=existing['model_revision'];a.data_revision=existing['data_revision']
    ms=api.model_info(a.model,revision=a.model_revision or 'main').sha
    ds=api.dataset_info(dataset,revision=a.data_revision or 'main').sha
    if not ms or not ds:raise RuntimeError('Could not resolve immutable revisions')
    model=ROOT/'assets'/'model';data=ROOT/'assets'/'data'
    print('Checkpoint revision:',ms,'test dataset revision:',ds,flush=True)
    files=['config.json','generation_config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json']
    snapshot_download(a.model,revision=ms,local_dir=model,allow_patterns=files)
    hf_hub_download(dataset,filename,repo_type='dataset',revision=ds,local_dir=data)
    required=[model/'config.json',model/'model.safetensors',model/'tokenizer.json',data/filename]
    if not all(f.is_file() for f in required):raise RuntimeError('Required assets missing')
    record={'model_id':a.model,'model_revision':ms,'dataset_id':dataset,'data_revision':ds,'model_dir':'assets/model','data_file':str((data/filename).relative_to(ROOT)),
            'python':sys.version.split()[0],'platform':platform.platform(),'files':[digest(f) for f in [*(model/k for k in files if (model/k).is_file()),data/filename]]}
    if manifest_path.exists() and record['files']!=existing['files']:raise RuntimeError('Downloaded bytes do not match pinned asset manifest')
    manifest_path.write_text(json.dumps(record,indent=2)+'\n');print('Verified asset manifest:',manifest_path)
if __name__=='__main__':main()
