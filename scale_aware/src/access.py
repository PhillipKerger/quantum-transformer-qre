"""Separate loading sensitivity for the Frobenius score oracle. Dimensions follow the affine head."""
from pathlib import Path
import sys,math
import numpy as np
import pandas as pd
from study import OUT,quant
from scale_cost import estimate
sys.path.insert(0,str(OUT.parents[1]/'src'))
from estimator import qrom_toffolis

def load_charge(rows,cols,bits,track):
    """Conditional KP/QROM accounting using the original ledger's conservative level schedule.
    Power-of-two padded tables. The common-scale attenuation is charged as one extra rotation slot.
    """
    if track=='A0':return 0,0,0
    lr,lc=(rows-1).bit_length(),(cols-1).bit_length()
    slots=2*(lr+lc)+1
    if track=='A1':return slots*bits,4*(lr+lc),bits
    if track!='B':raise ValueError(track)
    extra=bits;charge=slots*bits
    for k in [lr+i for i in range(lc)]+list(range(lr)):
        tof,aux=qrom_toffolis(2**k,bits,'selectswap')
        charge+=2*int(tof)
        extra=max(extra,bits+aux)
    return charge,0,extra

def run():
    out=[]
    eps=1e-3
    for kind in ['distil','gpt2']:
        df=pd.read_csv(OUT/f'rows_{kind}.csv')
        for condition in ['FF','useful','native']:
            g=df.query('n==256 and condition==@condition')
            b=np.ones(len(g)) if condition=='FF' else (g.t*g.beta_F).to_numpy()
            for route in ('LCU','QSVT'):
                m=estimate(256,b,g.logZ.to_numpy(),eps,route)
                # Four underlying input/weight oracles per score query. Hybrid operator-norm bound.
                lq=m['log10_calls_fixed']
                bits=np.ceil((lq+np.log10(8*4*37*2*np.pi/eps))*np.log2(10.)).astype(int)
                for track in ('A0','A1','B'):
                    v=dict(log10_input_calls=lq+np.log10(4),log10_score_calls=lq)
                    if track!='A0':
                        charges=[]
                        for b0 in bits:
                            s=load_charge(256,769,int(b0),track)
                            w=load_charge(769,64,int(b0),track)
                            charges.append([2*(s[0]+w[0]),2*(s[1]+w[1]),max(s[2],w[2])])
                        tof,qr,aux=np.array(charges).T
                        v.update(rotation_bits=bits,log10_access_Toffoli=lq+np.log10(tof),extra_load_workspace=aux)
                        if track=='A1':v.update(log10_qram_transactions=lq+np.log10(qr))
                    out.append(dict(model=kind,n=256,condition=condition,route=route,track=track,eps=eps,
                        **quant(v),access_cost_assumption={'A0':'free input oracles','A1':'free lookups, charged rotations','B':'charged select-swap QROM and rotations'}[track]))
    pd.DataFrame(out).to_csv(OUT/'access_sensitivity.csv',index=False,float_format='%.12g')
    print('Frobenius-only conditional access scenarios',len(out))
if __name__=='__main__':run()
