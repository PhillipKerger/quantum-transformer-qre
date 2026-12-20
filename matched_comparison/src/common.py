from pathlib import Path
import csv, json, os, sys, hashlib
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
CK=ROOT.parent/'centered_key'
P9=ROOT.parent/'normalization_sensitivity'
P10=ROOT.parent/'scale_aware'
for module in (CK,P9,P10):
    sys.path.insert(0,str(module/'src'))
CFG=json.loads((ROOT/'protocol.json').read_text())
N=CFG['context']
MODELS=('distil','gpt2')
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def read(name):
    return json.loads((OUT/name).read_text())
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def configs():
    return [('t'+str(float(t)), 'tau',float(t)) for t in CFG['temperature_multipliers']]+[
        ('win'+str(w),'win',w) for w in CFG['window_with_four_initial_tokens']]+[
        ('top'+str(k),'top',k) for k in CFG['top_k']]+[(s,s,0) for s in CFG['controls']]
def macs(mode,value,layers):
    if mode in ('FF','SS'):return None
    if mode=='tau' and value==0:return 0
    keys=min(N,value+4) if mode=='win' else N
    vals=value if mode=='top' else keys
    return int(layers*768*(keys+vals))
