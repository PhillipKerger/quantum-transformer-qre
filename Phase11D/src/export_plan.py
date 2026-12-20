import sys,math,json
sys.path.insert(0,"centered_key/src")
import resources as r
from oracle import plan
out=[]
for n in [256,512,1024]:
    for b in (26,30,34,40):
        for cap in [128,256,512,1024,2048,None]:
            p=plan(n,64,b,cap)
            out.append((n,b,cap,p['lookup_toffoli'],p['extra_control_toffoli'],p['logical_peak_oracle'],p['widths']))
print(json.dumps(out))