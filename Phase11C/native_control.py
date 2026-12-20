# Supplement after the fixed t=0.925 analysis. No refit and no retuning.
from phase11c import *
@torch.inference_mode()
def native_control():
    wiki,news=data();output=[]
    for m in MODELS:
        a=model(m);params,_,qs,ks=fit(a,m,wiki)
        idx,rank,_=select_heads(qs,ks,params)
        del qs,ks
        for docs,ids,_ in each(news,m):
            x=Capture('t1.0',True)
            with x.apply(m):
                v=a(ids,use_cache=False).logits[:,-1].clone()
            assert torch.isfinite(v).all()
            q,k=flat(x)
            val=[matstats(q,k,params,method) for method in METHODS]
            chosen=pick([u[2] for u in val],idx)
            l,h=FOCUS[m]
            err=tv(val[2][-1],val[0][-1]).flatten(1).amax(1)
            assert float(err.max())<1e-7
            for j,item in enumerate(docs):
                z=chosen[j].ravel()[rank]
                r=dict(model=m,doc=item['doc'],base_B=float(val[0][0][j,l,h]),balanced_B=float(val[2][0][j,l,h]),
                  base_total=logsum(val[0][2][j]),balanced_total=logsum(val[2][2][j]),selected_total=logsum(z),tv_encoding=float(err[j]))
                for count in [1,4,8,16,32]:r['direct_'+str(count)]=logsum(z[count:])
                output.append(r)
        print('native supplement',m,flush=True)
        del a
    return output
if __name__=='__main__':
    rows=native_control()
    if os.environ.get('QC_STDOUT')=='1':
        s=packed(rows)
        print('PAYLOAD',len(s),hashlib.sha256(s.encode()).hexdigest())
        print('PACK '+s)
    else:
        dest=Path(os.environ.get('QC11C_OUTPUT','phase11c_results'))
        dest.mkdir(exist_ok=True)
        (dest/'native.json').write_text(json.dumps(rows,allow_nan=False))