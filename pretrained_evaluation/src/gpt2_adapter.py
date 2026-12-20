"""GPT-2/DistilGPT2 fixed-checkpoint, explicit causal pre-LN intervention.
For mode B each *supplied prefix* uses its own block-encoding scale. Only its
last position is an admissible next-token result (never reuse earlier logits).
"""
from __future__ import annotations
import math
import torch

MODES=('A','B','C')


def head_weight_bound_sq(attn, scale='headwise'):
    """Valid Frobenius bound squared including affine projection bias.
    GPT2 Conv1D stores W with shape (input_dim, output_dim), fused Q/K/V.
    Augment S with a 1 coordinate, W with the bias row. No parameter changes.
    """
    w=attn.c_attn.weight.detach();b=attn.c_attn.bias.detach()
    h=attn.num_heads;d=attn.head_dim
    if w.ndim!=2 or w.shape[1]!=3*h*d or b.numel()!=3*h*d:raise ValueError('Unexpected fused QKV shape')
    dtype=torch.float64 if w.dtype==torch.float64 else torch.float32
    sq=w.reshape(w.shape[0],3,h,d).to(dtype).square().sum(dim=(0,3))+b.reshape(3,h,d).to(dtype).square().sum(dim=2)
    if scale=='headwise':return sq.amax(dim=0)
    if scale=='shared':return sq.sum(dim=1).amax().expand(h)
    raise ValueError('unknown scale')


def guo_denominator(x,attn,scale='headwise',bound_sq=None):
    # x is exactly the pre-attention LayerNorm output, not a unit-normalized surrogate.
    dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
    alpha_s_sq=x.to(dtype).square().sum(dim=(1,2))+x.shape[1]
    bounds=head_weight_bound_sq(attn,scale) if bound_sq is None else bound_sq
    denom=alpha_s_sq[:,None]*bounds[None,:]
    if torch.any(denom<=0) or not torch.isfinite(denom).all():raise ValueError('invalid scale')
    return denom


def apply_attention(q,k,v,x,attn,mode,scale='headwise',bound_sq=None,diagnostics=False):
    # tensors B,H,N,D; only unpadded self-attention over each independent prefix.
    n=q.shape[-2];positions=torch.arange(n,device=q.device)
    causal=positions[None,:]<=positions[:,None]
    mean=v.cumsum(dim=-2)/(positions+1).view(1,1,n,1)
    if mode=='C':return mean,{}
    scores=q@k.transpose(-1,-2)
    if mode=='A':
        if attn.scale_attn_weights:scores=scores/math.sqrt(v.size(-1))
        if attn.scale_attn_by_inverse_layer_idx:scores=scores/float(attn.layer_idx+1)
        denom=None
    elif mode=='B':
        denom=guo_denominator(x,attn,scale,bound_sq)
        scores=scores/denom[...,None,None]
    else:raise ValueError('mode')
    p=torch.softmax(scores.masked_fill(~causal,torch.finfo(scores.dtype).min),dim=-1)
    g=p@v
    if not diagnostics:return g,{}
    u=causal.to(p.dtype)/(positions+1).view(n,1)
    tv=.5*(p-u).abs().sum(dim=-1)
    raw=(g-mean).norm(dim=-1)
    # Record each head at each sequence's LAST query; also within-prefix aggregates.
    d={'attention_tv_last':tv[:,:,-1].detach().cpu(),
       'attention_tv_prefix_mean':tv.mean(dim=-1).detach().cpu(),
       'raw_minus_mean_last_l2':raw[:,:,-1].detach().cpu(),
       'logit_abs_max_last':scores[:,:,-1,:].abs().amax(dim=-1).detach().cpu()}
    if denom is not None:
        d['guo_denominator']=denom.detach().cpu()
        # Conditioned bound for each last query, including augmented S row and W norms.
        norms=(x.to(denom.dtype).square().sum(dim=-1)+1).sqrt()
        beta=norms[:,-1]*norms.amax(dim=-1)/norms.square().sum(dim=-1)
        d['factor_tv_bound_last']=torch.tanh(beta[:,None]/2).expand_as(tv[:,:,-1]).detach().cpu()
        if torch.any(scores.abs().amax(dim=(-1,-2))>1.00001):raise AssertionError('Guo norm premise violated')
        if torch.any(tv[:,:,-1]>d['factor_tv_bound_last'].to(tv.device)+1e-6):raise AssertionError('TV factor bound violated')
    return g,d


class FrozenGPT2:
    def __init__(self, model, scale='headwise'):
        self.model=model.eval();self.scale=scale
        if model.config.model_type!='gpt2' or getattr(model.config,'add_cross_attention',False):raise ValueError('GPT-2 self-attention required')
        if any(getattr(b.attn,'reorder_and_upcast_attn',False) for b in model.transformer.h):raise ValueError('upcast-attention variant requires separate parity implementation')
        self.bounds=[head_weight_bound_sq(b.attn,scale) for b in model.transformer.h]

    @torch.inference_mode()
    def forward(self,ids,mode,diagnostics=False,all_logits=False):
        if mode not in MODES or ids.ndim!=2 or ids.shape[1]<1 or ids.shape[1]>self.model.config.n_positions:raise ValueError('invalid mode/ids')
        if all_logits and mode=='B':raise ValueError('B has a global prefix-dependent scale; earlier positions are not valid causal predictions')
        model=self.model;tr=model.transformer;n=ids.shape[1];b=ids.shape[0]
        hidden=tr.drop(tr.wte(ids)+tr.wpe(torch.arange(n,device=ids.device)[None,:]))
        head_rows=[];layer_states=[];layer_rows=[]
        for li,block in enumerate(tr.h):
            before=hidden; x=block.ln_1(before);attn=block.attn
            q,k,v=attn.c_attn(x).split(attn.split_size,dim=-1)
            def reshape(a):return a.reshape(b,n,attn.num_heads,attn.head_dim).transpose(1,2)
            q,k,v=map(reshape,(q,k,v))
            out,d=apply_attention(q,k,v,x,attn,mode,self.scale,self.bounds[li],diagnostics)
            attn_out=attn.resid_dropout(attn.c_proj(out.transpose(1,2).contiguous().reshape(b,n,-1)))
            r=hidden+attn_out
            hidden=r+block.mlp(block.ln_2(r))
            if diagnostics:
                # input residual to each pre-LN, actual std with learned affine LN and epsilon.
                layer_rows.append({'layer':li,'pre_ln1_input_std_last':before[:,-1,:].std(dim=-1,unbiased=False).cpu(),
                                   'pre_ln2_input_std_last':r[:,-1,:].std(dim=-1,unbiased=False).cpu(),
                                   'post_block_norm_last':hidden[:,-1,:].norm(dim=-1).cpu(),
                                   'pre_attn_aug_norm_last':(x[:,-1,:].square().sum(dim=-1)+1).sqrt().cpu()})
                layer_states.append(hidden[:,-1,:].detach().cpu())
                head_rows.append(d)
        hidden=tr.ln_f(hidden)
        logits=model.lm_head(hidden if all_logits else hidden[:,-1,:])
        return {'logits':logits,'head_rows':head_rows,'layer_rows':layer_rows,'layer_states':layer_states,'final_hidden':hidden[:,-1,:].detach().cpu()}

    @torch.inference_mode()
    def validate_parity(self,ids,atol=3e-4,rtol=3e-5):
        ref=self.model(input_ids=ids,use_cache=False,return_dict=True).logits
        got=self.forward(ids,'A',all_logits=True)['logits']
        diff=(ref-got).abs();passed=torch.allclose(got,ref,atol=atol,rtol=rtol)
        return {'passed':bool(passed),'shape':list(ref.shape),'max_abs':float(diff.max()),'mean_abs':float(diff.mean()),'atol':atol,'rtol':rtol,
                'top1_equal':bool(torch.equal(ref.argmax(dim=-1),got.argmax(dim=-1)))}
