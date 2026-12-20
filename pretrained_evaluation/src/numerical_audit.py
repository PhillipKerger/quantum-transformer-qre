"""Check full-context stock A and float32-vs-float64 B/C on prespecified pilot anchors."""
import os,json,csv
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch
from transformers import AutoModelForCausalLM
from gpt2_adapter import FrozenGPT2
ROOT=Path(__file__).resolve().parents[1]

def main():
    torch.set_num_threads(4)
    anchors=json.loads((ROOT/'results/pilot20/anchors.json').read_text())
    m=AutoModelForCausalLM.from_pretrained(ROOT/'assets/model',local_files_only=True,use_safetensors=True,trust_remote_code=False,attn_implementation='eager',torch_dtype=torch.float32).eval()
    adapter=FrozenGPT2(m)
    with torch.inference_mode():
        t=torch.tensor([anchors[0]['ids']],dtype=torch.long)
        native=m.lm_head(m.transformer(input_ids=t,use_cache=False,return_dict=True).last_hidden_state[:,-1,:])
        a=adapter.forward(t,'A')['logits'];r={'n':1024,'max_abs_last_logit_error':float((a-native).abs().max()),'top1_equal':bool(a.argmax()==native.argmax()),'allclose':bool(torch.allclose(a,native,atol=3e-4,rtol=3e-5))}
        assert r['allclose'] and r['top1_equal'];print('1024 A parity:',r,flush=True)
    rows=[]
    for dtype in (torch.float32,torch.float64):
        m=m.to(dtype=dtype);adapter=FrozenGPT2(m)
        for doc in anchors[:3]:
            for n in (64,256,1024):
                t=torch.tensor([doc['ids'][-n:]])
                b=adapter.forward(t,'B')['logits'][0].double().log_softmax(dim=-1);c=adapter.forward(t,'C')['logits'][0].double().log_softmax(dim=-1)
                row={'document_index':doc['document_index'],'n':n,'dtype':str(dtype),'BC_tv':float(.5*(b.exp()-c.exp()).abs().sum()),'BC_delta_nll':float(b[doc['target']]-c[doc['target']]),'top1_agree':bool(b.argmax()==c.argmax())};rows.append(row);print(row,flush=True)
    (ROOT/'results/pilot20/numerical_audit.json').write_text(json.dumps({'stock_1024_parity':r,'scope':'first 3 preselected pilot documents, paired 64/256/1024, no claim of population inference','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
