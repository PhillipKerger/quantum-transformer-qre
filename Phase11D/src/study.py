"""Frozen selection rule, document bootstrap and comparative resource ledger."""
import numpy as np, json,hashlib,zlib,base64,csv,sys
from floors import D, floor
from pathlib import Path
from reanalyze import write,read
LN=np.log(10)
MODELS=['pythia','opt','smol']; NS=(256,512,1024);SHOTS=(64,435,15625)
SEED=20261224
def unpack(path):
    blocks={};buf=None
    for line in path.read_text().splitlines():
        if line.startswith('BEGIN '):
            _,name,size,sha=line.split();buf=[]
        elif line.startswith('PAY '):buf.append(line[4:])
        elif line.startswith('END '):
            assert name==line.split()[1] and name not in blocks
            text=''.join(buf).encode()
            assert int(size)==len(text) and hashlib.sha256(text).hexdigest()==sha,name
            blocks[name]=json.loads(zlib.decompress(base64.b64decode(text)));buf=None
    assert buf is None
    meta=blocks.pop('anchors')
    assert len(meta)==160
    (D/'inputs/anchors11d.json').write_text(json.dumps(meta,indent=1))
    for m in MODELS:
        for n in NS:
            out={}
            for tag,num in [('cal',32),('test',128)]:
                pieces=[]
                for i in range(16,num+1,16):
                    block=blocks.pop(f'{m}_{n}_{tag}_{i:03}')
                    arr={k:np.frombuffer(base64.b64decode(b),dtype=np.dtype(d)).reshape(shape) for k,(d,shape,b) in block.pop('data').items()}
                    pieces.append(arr)
                    for k,v in block.items():out.setdefault(tag+'_'+k,[]).extend(v if isinstance(v,list) else [v])
                for k in pieces[0]:out[tag+'_'+k]=np.concatenate([z[k] for z in pieces],axis=0)
            np.savez_compressed(D/'inputs'/f'{m}_{n}.npz',**out)
    assert not blocks
def pick(c,idx):
    return c[:,np.arange(len(idx)),idx]
def logsum(z):
    return np.logaddexp.reduce(z*LN,axis=-1)/LN
def cap(v):
    i=v[:,:2].argmin(-1);gain=v[:,:2].min(-1)-v[:,2]
    ix=np.argsort(-gain,kind='stable')[:len(i)//4]
    i[ix[gain[ix]>0]]=2
    return i
def tail(v):
    return np.partition(v,-4,axis=0)[-4:].mean(0)
def greedy(c,starts):
    h=c.shape[1]
    i=min(starts,key=lambda x:tail(logsum(pick(c,x)))).copy()
    for _ in range(48):
        s=pick(c,i)*LN;neg=np.full((len(c),1),-np.inf)
        left=np.logaddexp.accumulate(np.column_stack([neg,s]),axis=1)[:,:-1]
        right=np.logaddexp.accumulate(np.column_stack([neg,s[:,::-1]]),axis=1)[:,:-1][:,::-1]
        rest=np.logaddexp(left,right)
        trial=tail(np.logaddexp(rest[...,None],c*LN)/LN)
        if (i==2).sum()==h//4:trial[i!=2,2]=np.inf
        row,k=np.unravel_index(trial.argmin(),trial.shape)
        if trial[row,k]>=tail(logsum(pick(c,i)))-1e-10:break
        i[row]=k
    assert (i==2).sum()<=h//4
    return i
def rules(c,m):
    h=c.shape[1];zero=np.zeros(h,dtype=int)
    old=sorted([x for x in read('heads') if x['model']==m],key=lambda r:(int(r['layer']),int(r['head'])))
    frozen=np.array([['base','diag','balanced'].index(x['choice']) for x in old])
    assert len(frozen)==h
    med=cap(np.median(c,axis=0));upper=cap(np.quantile(c,.95,axis=0));these=[zero,med,upper]
    chosen=greedy(c,these)
    assert tail(logsum(pick(c,chosen)))<=min(tail(logsum(pick(c,k))) for k in these)+1e-7
    return dict(identity=zero,old11c=frozen,cap_median=med,cap_p95=upper,cap_tail=chosen)
def q95(x):return np.quantile(x,.95,axis=0)
def interval(x):return np.quantile(x,[.025,.975])
def worst(x):return x.reshape(64,2).max(1)
def run():
    meta=json.loads((D/'inputs/anchors11d.json').read_text())
    cal=meta[:32];test=meta[32:]
    assert {x['corpus'] for x in cal}=={'wiki'} and {x['corpus'] for x in test}=={'news'}
    assert len({x['article_sha256'] for x in meta})==96 and not {r['article_sha256'] for r in meta}&{r['article_sha256'] for r in read('anchors')}
    docs=[]
    for a,b in zip(test[::2],test[1::2]):
        assert a['doc']==b['doc'] and a['article_sha256']==b['article_sha256'] and a['anchor']==0 and b['anchor']==1
        assert min(b[m+'_position']-a[m+'_position'] for m in MODELS)>=64
        docs.append(a['doc'])
    assert len(set(docs))==64
    cost=[];quality=[];integrity=[];hybrid=[];select=[];paired=[];precision=[];gains=[]
    boot=np.random.default_rng(SEED).integers(64,size=(10000,64))
    for m in MODELS:
        for n in NS:
            f=floor(n);z=np.load(D/'inputs'/f'{m}_{n}.npz',allow_pickle=False)
            train=z['cal_cc']/1e6;h=train.shape[1];ruleset=rules(train,m)
            assert train.shape==(32,h,3) and h==(270 if m=='smol' else 144)
            testc=z['test_cc']/1e6
            assert testc.shape==(128,h,3) and testc.min()>=np.log10(f['min_loader_ccx'])-1e-6
            v=z['test_variance'].astype(float);err=z['test_gap'];k=z['test_quality']
            assert np.isfinite(testc).all() and np.isfinite(k).all() and k.shape==(128,7,3)
            base=dict(model=m,n=n)
            integrity.append(dict(**base,heads=h,rows=h*128,cached_patch_max_logprob=z['test_patch'].max(),
                  first_batch_full_vs_cached_max_tv=z['test_full_gap'].max(),inverse_max=z['test_inverse'].max(),
                  transform_max_tv=z['test_transform'].max(),gap_max=err.max(),gap_over_eps=(err>.001).sum(),
                  docs_with_error=(((err>.001).reshape(64,-1)).any(1)).sum()))
            for delta in (.05,.01):
                necessary=np.maximum(1,np.ceil(np.maximum(v-.004,0)/delta**2))
                exact=np.maximum(1,np.ceil(v/delta**2))
                precision.append(dict(**base,delta=delta,rows=v.size,variance_median=np.median(v),variance_p95=q95(v.ravel()),
                        median_K_exact=np.median(exact),p95_K_exact=q95(exact.ravel()),median_K_TV_bound=np.median(necessary),
                        p95_K_TV_bound=q95(necessary.ravel()),max_K_TV_bound=necessary.max(),
                        median_total_K_bound=np.median(necessary.sum(1)),over64_exact=(exact>64).mean(),
                        over435_exact=(exact>435).mean(),over15625_exact=(exact>15625).mean()))
            bydoc={}
            for tag,idx in ruleset.items():
                dense=int((idx==2).sum());diag=int((idx==1).sum())
                cc=pick(testc,idx);bc=pick(z['test_bits'],idx);deg=pick(z['test_degree'],idx)
                ordered=np.argsort(-np.quantile(pick(train,idx),.95,axis=0),kind='stable')
                total=logsum(cc);doc=worst(total);bydoc[tag]=doc
                table=bc.sum(-1)*64*n/2**23
                cost.append(dict(**base,rule=tag,heads=h,dense=dense,diag=diag,cal_tail=tail(logsum(pick(train,idx))),
                    median=np.median(doc),p95=q95(doc),max=doc.max(),angle_table_MiB_med=np.median(table),angle_table_MiB_peak=table.max(),
                    maps_MiB=(dense*65536+diag*512)/2**20,cold_dense_macs=dense*4096*n,append_query_dense_macs=dense*8192,
                    append_query_diag_scalars=diag*128,group_dot_macs=h*64*(n//16),max_bits=bc.max(),
                    max_degree=deg.max(),median_degree=np.median(deg),p95_degree=q95(deg.ravel()),direct_gates=h*f['direct_state_gates'],
                    classic_vector_ops=h*f['classic_vector_ops']))
                for rank,i in enumerate(ordered):
                    l,t=divmod(int(i),9 if m=='smol' else 12)
                    select.append(dict(**base,rule=tag,layer=l,head=t,method=['base','diag','balanced'][idx[i]],cal_rank=rank+1))
                if tag=='cap_tail':
                    for r in [0,1,4,8,16,32,h//2,h-1,h]:
                        rest=ordered[r:];direct=r*f['direct_state_gates']
                        rem=logsum(cc[:,rest]) if len(rest) else np.full(len(cc),-np.inf)
                        mix=np.logaddexp(rem*LN,np.log(direct) if direct else -np.inf)/LN
                        ratio=worst(mix)-np.log10(h*f['direct_state_gates'])
                        hybrid.append(dict(**base,direct=r,remaining=h-r,direct_gates=direct,direct_host_ops=r*f['direct_host_ops'],
                            rem_med=np.median(worst(rem)) if r<h else '',rem_p95=q95(worst(rem)) if r<h else '',
                            median_log10_ratio=np.median(ratio),p95_log10_ratio=q95(ratio),min_log10_ratio=ratio.min(),
                            min_gate_count=(h-r)*f['min_loader_ccx']+direct,all_direct=h*f['direct_state_gates']))
            for tag in ('identity','old11c','cap_median','cap_p95'):
                a,b=bydoc['cap_tail'],bydoc[tag]
                dif=np.quantile(a[boot],.95,axis=1)-np.quantile(b[boot],.95,axis=1)
                lo,hi=interval(dif)
                gains.append(dict(**base,reference=tag,p95_change=q95(a)-q95(b),lo=lo,hi=hi,more=int((a-b>1e-7).sum()),
                                  equal=int((abs(a-b)<=1e-7).sum()),less=int((a-b< -1e-7).sum())))
            docdata=[dict(**base,doc=d,**{tag:v[i] for tag,v in bydoc.items()}) for i,d in enumerate(docs)]
            for j,K in enumerate(SHOTS):
                tab=k[:,1+2*j:3+2*j].reshape(64,2,2,3).mean((1,2))
                result=dict(**base,K=K,docs=64,replicates=2,native_nll=k[:,0,0].mean())
                for col,w in enumerate(['delta','tv','top1']):
                    t=tab[:,col];lo,hi=interval(t[boot].mean(1))
                    result.update({w:t.mean(),w+'_lo':lo,w+'_hi':hi})
                    for i in range(64):docdata[i][w+'_'+str(K)]=t[i]
                result.update(mean_pass=int(result['tv']<=.05 and result['delta']<=.10),
                        upper_pass=int(result['tv_hi']<=.05 and result['delta_hi']<=.10),
                        floor_ccx=h*K*f['min_loader_ccx'],ratio_floor=K*f['vector_ops_ratio'],
                        conditional_med_log10_ccx=np.median(bydoc['cap_tail'])+np.log10(K))
                quality.append(result)
            paired.extend(docdata)
    for name,arr in [('costs',cost),('quality',quality),('integrity',integrity),('hybrid',hybrid),
                     ('policies',select),('documents',paired),('variance',precision),('paired_tail',gains)]:
        write(name+'.csv',arr)
if __name__=='__main__':
    if len(sys.argv)>1:unpack(D/Path(sys.argv[1]))
    run()
