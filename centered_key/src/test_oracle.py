import unittest
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax,logsumexp
from resources import OUT,budget,loaded_cost
from oracle import (tree,code,decode,amplitudes,rounded_diagonal,lookup,circuit,simulate,
                    dagger,plan,select_plan,ucry,levels)
from baseline import fwht
from study import writes

class Audit(unittest.TestCase):
    def setUp(self):self.rng=np.random.default_rng(127)
    def test_signed_real_tree(self):
        for d in [2,4,8,64]:
            x=self.rng.normal(size=(10,d));x[0,:d//2]=0
            a=amplitudes(tree(x))
            np.testing.assert_allclose(a,x/np.linalg.norm(x,axis=1)[:,None],atol=2e-15)
    def test_quantized_bound(self):
        for b in [8,16,26]:
            q=self.rng.normal(size=64);k=self.rng.normal(size=(64,64))
            c=k.mean(0)
            g,M=rounded_diagonal(q,k,c,b)
            self.assertLess(max(abs(g-(k-c)@q/(M*np.linalg.norm(q)))),13*np.pi/2**b)
    def test_qrom_under_superposition(self):
        for width in [1,2,4,8]:
            addr=[0,1,2];b=1
            data=self.rng.integers(0,2,size=8)
            h=levels(8//width)
            scratch=list(range(3,3+b*width+max(0,h-1)))
            n=3+len(scratch)
            gates=lookup(data,addr,scratch,b,width)
            start=np.zeros(1<<n)
            start[np.arange(8)<<(n-3)]=1/np.sqrt(8)
            y=simulate(gates,n,start)
            for i in np.flatnonzero(abs(y)>1e-10):
                self.assertEqual((i>>(n-4))&1,data[i>>(n-3)])
            np.testing.assert_allclose(simulate(dagger(gates),n,y),start,atol=1e-13)
    def test_gate_count_for_swap_widths(self):
        for L in [1,2,8,16,64,256]:
            for b in [1,2,7]:
                price,w,lam=select_plan(L,b)
                a=levels(L)
                u=lookup(np.arange(L)%(2**b),list(range(a)),list(range(a,a+w)),b,lam)
                self.assertEqual(2*Counter(t[0] for t in u)['ccx'],price)
    def test_explicit_controlled_inverse(self):
        # Low bit width intentionally exercises nontrivial swap routing.
        q=np.array([1.,-1.,.2,-.8]);k=self.rng.normal(size=(4,4))
        c=k.mean(0)
        for controlled in [False,True]:
            seq,w,ext=circuit(q,k,c,2,controlled)
            x=np.zeros(1<<w)
            shift=1<<(w-1-ext) if controlled else 0
            ids=(np.arange(4)<<(w-2))+shift
            x[ids]=[.1,-.2,.3,.4];x/=np.linalg.norm(x)
            z=simulate(seq,w,x)
            r,M=rounded_diagonal(q,k,c,2)
            np.testing.assert_allclose(z[ids],x[ids]*r,atol=1e-13)
            np.testing.assert_allclose(simulate(dagger(seq),w,z),x,atol=1e-13)
            if controlled:
                low=np.roll(x,-shift)
                np.testing.assert_allclose(simulate(seq,w,low),low,atol=1e-13)
    def test_zero_query_and_constant(self):
        q=np.ones(64);k=np.ones((16,64));c=k.mean(0)
        self.assertEqual(rounded_diagonal(q,k,c,26)[1],0)
        np.testing.assert_array_equal(rounded_diagonal(q*0,k,c,26)[0],np.zeros(16))
    def test_causality_and_jensen(self):
        q=self.rng.normal(size=64);k=self.rng.normal(size=(256,64))
        c=k[:224].mean(0)
        for n in [225,246,256]:
            a=k[:n]@q;b=(k[:n]-c)@q
            np.testing.assert_allclose(softmax(a),softmax(b),atol=1e-12)
            gp=np.array([np.log(len(x))+np.mean(x) for x in np.array_split(b,16)])
            self.assertLessEqual(logsumexp(gp),logsumexp(b)+1e-12)
            self.assertGreaterEqual(logsumexp(gp),np.log(n)+np.mean(b)-1e-12)
    def test_cache_updates_exact(self):
        k=self.rng.normal(size=(256,64));c=k[:224].mean(0)
        r=np.linalg.norm(k-c,axis=1);M=r[:224].max()
        table=list(code(np.arccos(r[:224]/M),26));fresh=0;count=0
        for i in range(224,256):
            if r[i]>M:
                M=r[i];table=list(code(np.arccos(r[:i]/M),26));count+=i
            table.append(int(code(np.arccos(r[i]/M),26)));count+=64
            fresh+=64*(i+1)
            np.testing.assert_array_equal(table,code(np.arccos(r[:i+1]/M),26))
        g=pd.DataFrame({'root_rewrites':[count-2048],'record_count':[0]})
        w=writes(g,256)
        self.assertEqual(w['fresh_updates'],fresh)
        self.assertEqual(w['frozen_updates'][0],count)
    def test_cheaper_plan_and_peak(self):
        p=plan(256,64,26);low=plan(256,64,26,512);u=plan(256,64,26,unary=True)
        self.assertEqual((p['lookup_toffoli'],low['lookup_toffoli'],u['lookup_toffoli']),(7996,8188,65480))
        self.assertEqual((p['logical_peak_oracle'],low['logical_peak_oracle']),(856,441))
        self.assertLessEqual(low['lookup_work'],512)
    def test_group_cost_order(self):
        b=np.array([7.,26.,300.])
        r1=budget(256,b,np.log(256))
        r2=budget(256,b,np.log(256)+.3)
        self.assertTrue(np.all(r1['log10_calls']>=r2['log10_calls']))
        self.assertTrue(np.isfinite(r1['log10_calls']).all())
        self.assertTrue(np.all(loaded_cost(r1,256,26,'select')['log10_loader_ccx']<loaded_cost(r1,256,26,'unary')['log10_loader_ccx']))
    def test_direct_gray_transform(self):
        v=self.rng.uniform(-np.pi,np.pi,size=64)
        seq=ucry(v,list(range(6)),6)
        np.testing.assert_allclose(fwht(v)*2,[x[2] for x in seq if x[0]=='ry'],atol=1e-14)
    def test_precision_rejection(self):
        with self.assertRaises(ValueError):budget(256,500.,5.)
        with self.assertRaises(ValueError):select_plan(64,26,10)
        with self.assertRaises(ValueError):levels(63)
    def test_precision_floor(self):
        x=np.array([1.,2.,4.])
        v=budget(256,x,np.log(256))
        self.assertTrue(np.all(10**v['log10_success_floor']<=np.exp(-x)/4))
    def test_measured_examples(self):
        g=pd.read_csv(OUT/'loader_checks.csv')
        self.assertEqual(len(g),192)
        self.assertLess(g.float64_state_l2.max(),.0005)
        self.assertLess(g.rounded_state_l2.max(),.000125)
        self.assertTrue((g.score_Linf<=g['bound']).all())
    def test_prefix_only(self):
        import json
        a=json.loads((OUT/'anchors.json').read_text())
        self.assertEqual(len({x['doc'] for x in a}),40)
        for m in ['distil','gpt2']:
            z=json.loads((OUT/f'checks_{m}.json').read_text())
            for y in z['conditions']:
                if y['split']=='pilot' and y['n']==256:self.assertLess(y['max_prefix_radius_error'],1e-3)
if __name__=='__main__':unittest.main()
