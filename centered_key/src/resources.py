"""Cost and error accounting for direct diagonal access to materialized classical Q and K."""
from pathlib import Path
import sys,math,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
sys.path.append(str(ROOT.parent/'scale_aware/src'))
from scale_cost import degree,log_aa
from oracle import plan
EPS=.001
BITS=26
LN10=np.log(10.)
def budget(size,B,lz,eps=EPS,bits=BITS):
    """lz is a lower bound for the shifted log-partition sum before angle rounding."""
    B,lz=np.broadcast_arrays(np.array(B,float),np.array(lz,float))
    delta=B*13*np.pi/(2.**bits)
    if np.max(delta)>eps/4:raise ValueError('angle budget exceeded')
    rho=(lz-delta-np.log(size)-B)/2
    if not np.isfinite(rho).all() or np.any(rho>1e-9) or np.any(B<=0):raise ValueError('incorrect radius or partition sum')
    d=np.maximum(degree(B/2,rho+math.log(eps/8),'Chebyshev'),1)
    logL=log_aa(rho-math.log(2)+math.log1p(-eps/4),eps,'fixed')
    q=logL+np.log(d+1)
    return dict(scale=B,degree=d,angle_score_bound=delta,log10_success_floor=2*(rho-math.log(2)+math.log1p(-eps/4))/LN10,
                log10_L=logL/LN10,log10_calls=q/LN10)

def loaded_cost(core,size,bits,track):
    """Per sqrt-softmax row signal operations, before external QSVT phases and AA reflections."""
    p=plan(size,64,bits,cap=(512 if track=='select512' else None),unary=(track=='unary'))
    d=core['degree']
    q=core['log10_calls']
    # One extra controlled signal per polynomial, all d other signals ordinary/adjoint.
    if track not in ('select','select512','unary','qram'):raise ValueError(track)
    base_to=0 if track=='qram' else p['lookup_toffoli']
    tof=q+np.log10(base_to+p['extra_control_toffoli']/(d+1))
    ry=q+np.log10(p['ry']+p['extra_control_ry']/(d+1))
    qbits=(int(np.log2(size))+6+1+bits+2 if track=='qram' else p['logical_peak_oracle'])
    return dict(log10_loader_ccx=tof,log10_loader_ry=ry,log10_loader_word_transactions=q+np.log10(14),
        logical_oracle_wires=qbits,angle_table_KiB=size*64*bits/8192,
        synthesis_error_bits=np.ceil((ry+np.log10(8/EPS))*np.log2(10)))
