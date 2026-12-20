"""Finite-instance counts for the *specified* unoptimized 10D/11C templates only.
Units are logical primitive operations. This module is independent of torch.
"""
import math,csv
from pathlib import Path
D=Path(__file__).resolve().parents[1]
def levels(n):
    if n<2 or n&(n-1):raise ValueError('power of two required')
    return n.bit_length()-1
def tables(n):
    return [n]+[n<<j for j in range(6)]
def choices(L,b,cap):
    a=levels(L)
    for s in range(a+1):
        lam=2**s;g=L//lam
        anc=b*lam+max(0,a-s-1)
        if cap is None or anc<=cap:
            yield 4*max(0,g-2)+2*b*(lam-1),anc,lam
def signal(n,b=26,cap=512):
    return sum(min(choices(L,b,cap))[0] for L in tables(n))
def fixed_calls(eps=.001):
    maxamp=(1-eps/4)/2
    ratio=math.acosh(4/eps)/math.atanh(maxamp)
    return 2*math.ceil((ratio-1)/2)+1
def classic(n):
    # 64d dot, 1 scale, stable softmax, 64 explicit weighted sums.
    return n*127+n+(n-1)+n+n+(n-1)+n+64*(2*n-1)
def direct_host(n):
    # s_i, max, subtract, half, exp. Bottom-up norms, atan2, round angles.
    # At most 4 arithmetic primitives plus 4 discretization primitives per node.
    # FWHT butterfly sums plus scaling and doubling. Gray-code permutation is indexing.
    h=levels(n)
    return 132*n-1+8*(n-1)+sum((j+2)*(1<<j) for j in range(h))
def necessary(s,delta,eps=.001):
    if not 0<=s<=1+1e-9 or not delta>0:raise ValueError('normalized variance or accuracy')
    return max(1,math.ceil(max(0.,s-4*eps)/delta**2))
def floor(n):
    levels(n);assert n>=256
    single=signal(n);L=fixed_calls()
    # In each block one controlled call adds 2*b*7 CCX.
    c=L*(2*single+2*26*7)
    direct=2*n-3
    return dict(n=n,universal_signal_ccx=16*n-56,template_min_single=single,
      no_cap_min_single=signal(n,26,None),min_amplification_length=L,
      min_total_signals=2*L,min_loader_ccx=c,direct_state_gates=direct,
      direct_host_ops=direct_host(n),classic_vector_ops=classic(n),
      state_gate_ratio=c/direct,state_all_ops_ratio=c/(direct+direct_host(n)),
      vector_ops_ratio=c/classic(n),break_even_ccx_per_vector_op=classic(n)/c,
      break_even_ccx_per_state_op=(direct+direct_host(n))/c,
      ccx_per_vector_for_435=c*435,ccx_per_vector_for_15625=c*15625,
      per_row_K64=c*64)
def emit():
    rows=[floor(2**i) for i in range(8,15)]
    with (D/'results/floors.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (D/'results/width_sensitivity.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['n','workspace_cap','b','lookup_ccx','min_fixed_ccx','ratio_classical_units'])
        for n in (256,512,1024):
            for cap in (128,256,512,1024,2048,None):
                for b in (26,30,34,40):
                    k=signal(n,b,cap);c=fixed_calls()*(2*k+14*b)
                    w.writerow([n,cap or 'unbounded',b,k,c,c/classic(n)])
    for r in rows[:3]:print(r)
if __name__=='__main__':emit()
