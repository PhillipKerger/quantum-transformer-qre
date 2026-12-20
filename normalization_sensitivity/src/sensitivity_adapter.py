"""Independent Phase-9 GPT2 intervention; valid augmented affine norm scales.
Only the final token of a separately provided prefix is a target prediction.
"""
from __future__ import annotations
import math
import torch

NORM_MODES=('FF','FS','SF','SS')  # input/weight, Frobenius or spectral
GUARD=1+1e-9  # FP64 approximation margin, not formal verified interval arithmetic


def spectral_sq(matrix):
    """Squared largest singular value using smaller Gram matrix in float64.
    Accepts batched ... x rows x columns matrices. Numerical, not exact interval bound.
    """
    z=matrix.double()
    gram=z@z.transpose(-1,-2) if z.shape[-2]<=z.shape[-1] else z.transpose(-1,-2)@z
    return torch.linalg.eigvalsh(gram,UPLO='L')[...,-1].clamp_min(0)*GUARD


def augmented_input(x):
    return torch.cat([x.double(),torch.ones((*x.shape[:-1],1),device=x.device,dtype=torch.float64)],dim=-1)


def input_scale_sq(x,kind):
    s=augmented_input(x)
    if kind=='F':return s.square().sum(dim=(-2,-1))*GUARD
    if kind=='S':return spectral_sq(s)
    raise ValueError(kind)


def weight_scales_sq(attn):
    w=attn.c_attn.weight.detach().double(); bias=attn.c_attn.bias.detach().double();h=attn.num_heads;d=attn.head_dim
    if w.shape[-1]!=3*h*d or bias.numel()!=3*h*d:raise ValueError('unsupported affine QKV projection')
    # [Q/K/V, heads, input+bias row, head-output]
    mat=torch.cat([w,bias[None,:]],dim=0).reshape(w.shape[0]+1,3,h,d).permute(1,2,0,3)
    f=mat.square().sum(dim=(-2,-1)).amax(dim=0)*GUARD
    s=spectral_sq(mat).amax(dim=0)
    if torch.any(s>f*(1+1e-8)) or torch.any(s<=0):raise AssertionError('invalid spectral weight factor')
    return {'F':f,'S':s}


def nativ_denominator(attn):
    a=math.sqrt(attn.head_dim) if attn.scale_attn_weights else 1.
    if attn.scale_attn_by_inverse_layer_idx:a*=float(attn.layer_idx+1)
    return a


def upward_cast(x,dtype):
    # Ensure conversion to lower precision cannot round the computed positive factor down.
    y=x.to(dtype)
    return torch.nextafter(y,torch.full_like(y,float('inf'))) if dtype!=torch.float64 else y


class SensitivityGPT2:
    def __init__(self,model):
        self.model=model.eval()
        if model.config.model_type!='gpt2' or model.config.add_cross_attention:raise ValueError('GPT2 self-attention required')
        if any(getattr(b.attn,'reorder_and_upcast_attn',False) for b in model.transformer.h):raise ValueError('unsupported upcast variant')
        self.weights=[weight_scales_sq(b.attn) for b in model.transformer.h]

    @torch.inference_mode()
    def forward(self,ids,mode='tau',t=1.,all_logits=False,diagnostics=True):
        if mode not in NORM_MODES+('tau',):raise ValueError('mode')
        if mode=='tau' and not 0<=t<=1:raise ValueError('t is inverse temperature relative to native, range [0,1]')
        if ids.ndim!=2 or not 1<=ids.shape[1]<=self.model.config.n_positions:raise ValueError('prefix shape')
        if all_logits and mode in NORM_MODES:raise ValueError('prefix-dependent scale: final position only')
        model=self.model;tr=model.transformer;B,N=ids.shape
        pos=torch.arange(N,device=ids.device);causal=pos[None,:]<=pos[:,None]
        h=tr.drop(tr.wte(ids)+tr.wpe(pos[None,:]));records=[]
        for li,block in enumerate(tr.h):
            x=block.ln_1(h);a=block.attn
            q,k,v=a.c_attn(x).split(a.split_size,dim=-1)
            def head(y):return y.reshape(B,N,a.num_heads,a.head_dim).transpose(1,2)
            q,k,v=map(head,(q,k,v))
            bden=None;alpha_s=None;alpha_w=None
            if mode=='tau' and t==0:
                g=v.cumsum(dim=-2)/(pos+1).view(1,1,N,1)
                tv=torch.zeros((B,a.num_heads),device=x.device);edges=torch.zeros_like(tv);raw=torch.zeros_like(tv);row_norm=torch.zeros_like(tv)
                eff=torch.zeros_like(tv);centered_row_norm=torch.zeros_like(tv)
            else:
                scores=q@k.transpose(-1,-2)
                if mode=='tau':
                    scores=scores/nativ_denominator(a)*t;eff=torch.full((B,a.num_heads),t,device=x.device)
                else:
                    alpha_s=input_scale_sq(x,mode[0]);alpha_w=self.weights[li][mode[1]]
                    bden=alpha_s[:,None]*alpha_w[None,:]
                    if not torch.isfinite(bden).all() or torch.any(bden<=0):raise AssertionError('invalid positive factors')
                    scores=scores/upward_cast(bden,scores.dtype)[...,None,None]
                    eff=(nativ_denominator(a)/bden)
                    # Mathematical premise ||QK^T/(alpha_s² alpha_w²)||_2 <=1;
                    # observed row-norm check guards implementation, not a proof of eigensolver rounding.
                    if scores[:,:,-1,:].norm(dim=-1).amax()>1.00001 or scores.abs().amax()>1.00001:raise AssertionError('norm premise violated')
                p=torch.softmax(scores.masked_fill(~causal,torch.finfo(scores.dtype).min),dim=-1)
                g=p@v
                if diagnostics:
                    tv=.5*(p[:,:,-1,:]-1/N).abs().sum(dim=-1)
                    edges=scores[:,:,-1,:].abs().amax(dim=-1)
                    row_norm=scores[:,:,-1,:].norm(dim=-1)
                    last=scores[:,:,-1,:]; centered_row_norm=(last-last.mean(dim=-1,keepdim=True)).norm(dim=-1)
                    raw=(g[:,:,-1,:]-v.mean(dim=-2)).norm(dim=-1)
            if diagnostics:
                rec={'layer':li,'attention_tv':tv.cpu(),'max_abs_score':edges.cpu(),'score_row_l2':row_norm.cpu(),'centered_score_row_l2':centered_row_norm.cpu(),'raw_mean_error_l2':raw.cpu(),'effective_t':eff.cpu()}
                if bden is not None:rec.update(alpha_s_sq=alpha_s[:,None].expand_as(eff).cpu(),alpha_w_sq=alpha_w[None,:].expand_as(eff).cpu(),denominator=bden.cpu())
                records.append(rec)
            out=a.resid_dropout(a.c_proj(g.transpose(1,2).contiguous().reshape(B,N,-1)))
            r=h+out;h=r+block.mlp(block.ln_2(r))
        h=tr.ln_f(h);logits=model.lm_head(h if all_logits else h[:,-1,:])
        return logits,h[:,-1,:],records
