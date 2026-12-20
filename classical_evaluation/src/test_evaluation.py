import unittest
import numpy as np
from evaluation import *

class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(12345)
        self.s=ln(self.rng.normal(size=(12,8)))[0]
        self.w=random_layer(self.rng,8)
    def test_guo_denominator_includes_value_weight(self):
        w=Layer(self.w.wq,self.w.wk,100*self.w.wv,self.w.m1,self.w.m2)
        self.assertAlmostEqual(guo_denominator(self.s,w),12*np.linalg.norm(w.wv,'fro')**2)
    def test_prefix_mean_matches_direct(self):
        got,_=attention(self.s,self.w,'C',True)
        expected=np.array([(self.s[:j+1]@self.w.wv).mean(axis=0) for j in range(len(self.s))])
        np.testing.assert_allclose(got,expected,atol=1e-12)
    def test_exact_row_softmax(self):
        for causal in [True,False]:
            for m in ['A','B']:
                a,_=attention(self.s,self.w,m,causal,chunk=3,diagnostics=True)
                den=np.sqrt(8) if m=='A' else guo_denominator(self.s,self.w)
                for j in range(12):
                    support=self.s[:j+1] if causal else self.s
                    p=softmax((self.s[j]@self.w.wq)@(support@self.w.wk).T/den)
                    np.testing.assert_allclose(a[j],p@(support@self.w.wv),atol=1e-12)
    def test_chunk_invariance(self):
        for m in ['A','B']:
            small,i=attention(self.s,self.w,m,chunk=1,diagnostics=True)
            big,j=attention(self.s,self.w,m,chunk=30,diagnostics=True)
            np.testing.assert_allclose(small,big,atol=1e-12);np.testing.assert_allclose(i['tv'],j['tv'],atol=1e-12)
    def test_first_query_identical_all_modes(self):
        a,_=attention(self.s,self.w,'A');b,_=attention(self.s,self.w,'B');c,_=attention(self.s,self.w,'C')
        np.testing.assert_allclose(a[0],b[0]);np.testing.assert_allclose(b[0],c[0])
    def test_singleton_paired(self):
        rows,states=run_paired(self.s[:1],[self.w]*2,self.rng.normal(size=(8,4)))
        np.testing.assert_allclose(states['A'],states['B']);np.testing.assert_allclose(states['B'],states['C'])
        self.assertEqual(rows[-1]['guo_tv']['max'],0)
    def test_uniform_bound_and_certificate(self):
        rows,_=run_paired(self.s,[self.w]*3,self.rng.normal(size=(8,4)))
        for r in rows:
            self.assertLessEqual(r['guo_tv']['max'],np.tanh(1/(2*len(self.s)))+1e-12)
            self.assertEqual(r['certified_fraction'],1.)
    def test_future_values_do_not_leak_in_causal(self):
        alt=self.s.copy();alt[6:]=ln(self.rng.normal(size=(6,8)))[0]
        for m in MODES:
            a,_=attention(self.s,self.w,m);b,_=attention(alt,self.w,m)
            np.testing.assert_allclose(a[:6],b[:6],atol=1e-12)
    def test_retrieval_control(self):
        for n in [16,64,512]:
            x=retrieval_episode(self.rng,n)
            self.assertEqual(x['A_correct'],1);self.assertLess(x['guo_tv'],np.tanh(1/(2*n)))
    def test_fidelity_vs_signed_vector(self):
        x=np.array([[1.,0.]])
        m=compare_hidden(x,-x)
        self.assertEqual(m['state_fidelity'][0],1.);self.assertEqual(m['l2'][0],2.)
    def test_layernorm_rejects_degenerate(self):
        with self.assertRaises(ValueError):ln(np.ones((1,8)))

if __name__=='__main__':unittest.main()
