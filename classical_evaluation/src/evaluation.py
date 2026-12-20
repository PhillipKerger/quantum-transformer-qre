"""Paired classical evaluation of Guo et al. (v3), on synthetic data only.
Single-head, causal/full, idealized post-LN; not a pretrained GPT architecture.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np

MODES = ('A', 'B', 'C')

@dataclass(frozen=True)
class Layer:
    wq: np.ndarray
    wk: np.ndarray
    wv: np.ndarray
    m1: np.ndarray
    m2: np.ndarray


def norm_rows(x):
    return np.linalg.norm(x, axis=-1)


def ln(x):
    z = x - x.mean(axis=-1, keepdims=True)
    gamma = norm_rows(z)
    if np.any(gamma <= 1e-14):
        raise ValueError('near-zero centered residual: idealized LayerNorm undefined/unstable')
    return z / gamma[:, None], gamma


def softmax(x):
    z = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def prefix_or_full_mean(s, causal):
    if causal:
        return np.cumsum(s, axis=0) / np.arange(1, len(s) + 1)[:, None]
    return np.broadcast_to(s.mean(axis=0), s.shape).copy()


def guo_denominator(s, w):
    # Common valid Frobenius subnormalization, including V. Known from input/weights.
    alpha_w = max(np.linalg.norm(a, 'fro') for a in (w.wq, w.wk, w.wv))
    alpha0 = float(np.sum(s * s) * alpha_w**2)
    if not alpha0 > 0:
        raise ValueError('positive Guo normalization required')
    return alpha0


def attention(s, w, mode, causal=True, chunk=128, diagnostics=False):
    if mode not in MODES or s.ndim != 2 or len(s) < 1 or chunk < 1:
        raise ValueError('bad mode/input/chunk')
    n = len(s)
    if mode == 'C':
        # Production surrogate never evaluates Q/K or constructs attention weights.
        return prefix_or_full_mean(s, causal) @ w.wv, None
    q, k, v = s @ w.wq, s @ w.wk, s @ w.wv
    denom = math.sqrt(q.shape[1]) if mode == 'A' else guo_denominator(s, w)
    out = np.empty((n, v.shape[1]))
    tv = np.empty(n) if diagnostics else None
    for start in range(0, n, chunk):
        end = min(start+chunk, n)
        p_logits = (q[start:end] @ k.T) / denom
        if causal:
            mask = np.arange(n)[None, :] <= np.arange(start, end)[:, None]
            p_logits = np.where(mask, p_logits, -np.inf)
        p = softmax(p_logits)
        out[start:end] = p @ v
        if diagnostics:
            u = mask / np.arange(start+1, end+1)[:, None] if causal else 1/n
            tv[start:end] = 0.5 * np.abs(p-u).sum(axis=1)
    return out, {'tv':tv, 'denominator':denom} if diagnostics else None


def gelu(x):
    return 0.5*x*(1+np.vectorize(math.erf, otypes=[float])(x/math.sqrt(2)))


def post_attention(s, g, w):
    h, gamma1 = ln(s+g)
    y, gamma2 = ln(h+gelu(h @ w.m1) @ w.m2)
    return y, gamma1, gamma2


def compare_hidden(x, y):
    cos = np.sum(x*y, axis=-1)/(norm_rows(x)*norm_rows(y))
    cos = np.clip(cos,-1,1)
    return {'l2':norm_rows(x-y), 'cosine_error':1-cos, 'state_fidelity':cos*cos,
            'trace_distance':np.sqrt(np.maximum(0,1-cos*cos))}


def pair_distribution(p,q):
    tiny = np.finfo(float).tiny
    return {'tv':0.5*np.abs(p-q).sum(axis=-1),
            'kl':np.sum(p*(np.log(np.maximum(p,tiny))-np.log(np.maximum(q,tiny))),axis=-1)}


def summarize(v):
    v=np.asarray(v)
    return {'mean':float(v.mean()),'max':float(v.max()),'min':float(v.min()),'last':float(v[-1])}


def run_paired(s, layers, unembed, causal=True, chunk=128):
    """Free rollout per mode; additionally compare B/C on identical B input each layer.

    All weights/masks/residual/FFN/LN shared. A=standard temperature; B=Guo;
    C=uniform causal/full mean. Guo denominator recomputed on B input per layer.
    """
    state={mode:s.copy() for mode in MODES}
    rows=[]
    for li,w in enumerate(layers,1):
        new={}; margins={}; g={}; info={}
        for mode in MODES:
            g[mode], info[mode]=attention(state[mode],w,mode,causal,chunk,diagnostics=True)
            new[mode], g1,g2=post_attention(state[mode],g[mode],w)
            margins[mode]=(g1,g2)
        # Fixed-input counterfactual isolates replacement of attention from accumulated drift.
        c_local,_=attention(state['B'],w,'C',causal,chunk)
        a_local,a_info=attention(state['B'],w,'A',causal,chunk,diagnostics=True)
        local_out,local_g1,local_g2=post_attention(state['B'],c_local,w)
        delta=norm_rows(g['B']-c_local)
        gamma1,gamma2=margins['B']
        K=1+np.linalg.norm(w.m1,2)*np.linalg.norm(w.m2,2)*(1+1/math.sqrt(2*math.pi*math.e))
        cert_ok=(delta<gamma1)&(2*K*delta/gamma1<gamma2)
        cert_bound=np.minimum(2,4*K*delta/(gamma1*gamma2))
        local_l2=norm_rows(new['B']-local_out)
        if np.any(cert_ok & (local_l2>cert_bound+1e-10)):
            raise AssertionError('fixed-input block certificate violated')
        # General bounded-row factor certificate (same denominator even for short prefixes).
        max_s=np.maximum.accumulate(norm_rows(state['B'])) if causal else np.full(len(s),norm_rows(state['B']).max())
        entry=norm_rows(state['B'])*max_s*np.linalg.norm(w.wq,2)*np.linalg.norm(w.wk,2)/info['B']['denominator']
        tv_bound=np.tanh(entry/2)
        if np.any(info['B']['tv']>tv_bound+1e-10):
            raise AssertionError('Guo TV bound violated')
        pair_bc=compare_hidden(new['B'],new['C']);pair_ab=compare_hidden(new['A'],new['B'])
        logits={m:new[m]@unembed for m in MODES}
        probs={m:softmax(logits[m]) for m in MODES}
        output={
            'layer':li,'n':len(s),'causal':causal,'guo_denominator':info['B']['denominator'],
            'standard_tv_same_B_input':summarize(a_info['tv']),
            'guo_tv':summarize(info['B']['tv']),'guo_tv_bound':summarize(tv_bound),
            'raw_BC_fixed_l2':summarize(delta),'raw_AB_fixed_l2':summarize(norm_rows(a_local-g['B'])),
            'fixed_BC_hidden_l2':summarize(local_l2),
            'certified_fraction':float(cert_ok.mean()),'fixed_certificate_bound':summarize(cert_bound),
            'B_gamma1':summarize(gamma1),'B_gamma2':summarize(gamma2),
            'C_rollout_gamma1':summarize(margins['C'][0]),'C_rollout_gamma2':summarize(margins['C'][1]),
            'C_fixed_gamma1':summarize(local_g1),'C_fixed_gamma2':summarize(local_g2),
            'A_gamma1':summarize(margins['A'][0]),'A_gamma2':summarize(margins['A'][1]),
        }
        for label, pair in [('BC',pair_bc),('AB',pair_ab)]:
            left,right=label
            for k,v in pair.items():output[f'{label}_hidden_{k}']=summarize(v)
            for k,v in pair_distribution(probs[left],probs[right]).items():output[f'{label}_predictive_{k}']=summarize(v)
            output[f'{label}_logit_l2']=summarize(norm_rows(logits[left]-logits[right]))
            output[f'{label}_argmax_agreement']=float(np.mean(np.argmax(probs[left],axis=1)==np.argmax(probs[right],axis=1)))
        rows.append(output);state=new
    return rows,state


def random_layer(rng,d,qk_gain=6.0):
    def mat(shape,op):
        x=rng.normal(size=shape);return x*(op/np.linalg.norm(x,2))
    return Layer(mat((d,d),qk_gain),mat((d,d),qk_gain),mat((d,d),1.0),mat((d,2*d),1.6),mat((2*d,d),1.6))


def retrieval_episode(rng,n,d=16,keys=6,gain=12.,opposite_probability=.75):
    """Hand-designed single-block associative retrieval stress case, not training/LM.

    Query requests a key that appears exactly once before it; distractor values
    preferentially disagree with target. Key and value subspaces are orthogonal
    and centered to preserve the semantics through ideal post-LN.
    """
    if n<4 or d<keys+3 or not 0<=opposite_probability<=1:raise ValueError('invalid episode')
    z=rng.normal(size=(d,keys+2));z-=z.mean(axis=0)
    basis,_=np.linalg.qr(z)
    key=basis[:,:keys];value=basis[:,keys];marker=basis[:,keys+1]
    target_key=int(rng.integers(keys));label=int(rng.integers(2));sign=2*label-1
    distractor_keys=rng.choice([k for k in range(keys) if k!=target_key],n-1)
    vs=np.where(rng.random(n-1)<opposite_probability,-sign,sign)
    loc=int(rng.integers(n-1));distractor_keys[loc]=target_key;vs[loc]=sign
    s=np.empty((n,d));t=.5;a=math.sqrt(1-t*t)
    s[:-1]=a*key[:,distractor_keys].T+t*vs[:,None]*value
    s[-1]=a*key[:,target_key]+t*marker
    wq=wk=gain*(key@key.T);wv=np.outer(value,value)
    layer=Layer(wq,wk,wv,np.zeros((d,d)),np.zeros((d,d)))
    unembed=8*np.stack([-value,value],axis=1)
    # Only final query is evaluated: exact probabilities, no full attention matrix required.
    q=s[-1]@wq;k=s@wk;v=s@wv
    pA=softmax((q@k.T)/math.sqrt(d));pB=softmax((q@k.T)/guo_denominator(s,layer))
    g={'A':pA@v,'B':pB@v,'C':v.mean(axis=0)}
    result={'n':n,'opposite_probability':opposite_probability,'label':label,'target_position':loc,'guo_tv':float(.5*np.abs(pB-1/n).sum()),
            'standard_tv':float(.5*np.abs(pA-1/n).sum()),'raw_BC_l2':float(np.linalg.norm(g['B']-g['C']))}
    prob={}
    for m in MODES:
        h,g1,g2=post_attention(s[-1:],g[m][None,:],layer);p=softmax((h@unembed)[0]);prob[m]=p
        result[f'{m}_correct']=int(np.argmax(p)==label);result[f'{m}_nll']=float(-math.log(p[label]))
        result[f'{m}_target_probability']=float(p[label]);result[f'{m}_gamma1']=float(g1[0]);result[f'{m}_gamma2']=float(g2[0]);
    for pair in ['AB','BC']:
        result[f'{pair}_predictive_tv']=float(.5*np.abs(prob[pair[0]]-prob[pair[1]]).sum())
    return result
