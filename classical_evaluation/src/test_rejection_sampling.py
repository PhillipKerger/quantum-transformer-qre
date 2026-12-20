import math,unittest
import numpy as np
from rejection_sampling import *
from evaluation import softmax,ln

class CountingRows:
    def __init__(self,x):self.x=x;self.reads=0
    def __len__(self):return len(self.x)
    def __getitem__(self,i):
        if not isinstance(i,(int,np.integer)):raise ValueError('not random row access')
        self.reads+=1;return self.x[i]

class TestRejection(unittest.TestCase):
    def test_empirical_exact_distribution(self):
        x=np.array([-1.,-.3,0.,.4,1.]);m=len(x)
        idx,p=sample_softmax_support(m,lambda i:x[i],1.,40000,np.random.default_rng(12))
        observed=np.bincount(idx,minlength=m)/len(idx);expected=softmax(x)
        self.assertLess(np.max(np.abs(observed-expected)),.012)
        self.assertLess(abs(p/len(idx)-m*math.e/np.exp(x).sum()),.08)
    def test_uniform_no_rejections(self):
        idx,p=sample_softmax_support(7,lambda i:0.,0.,300,np.random.default_rng(23))
        self.assertEqual(p,300);self.assertTrue(np.all(idx<7))
    def test_invalid_observed_bound(self):
        with self.assertRaises(ValueError):sample_softmax_support(1,lambda i:2.,1.,1,np.random.default_rng(12))
    def test_lazy_row_access_and_mask(self):
        s=CountingRows(np.eye(8));I=np.eye(8)
        y,info=guo_sampled_row(s,2,I,I,I,8.,1/8,100,np.random.default_rng(2))
        self.assertEqual(s.reads,info['row_reads']);self.assertTrue(np.all(y[3:]==0));self.assertAlmostEqual(y.sum(),1.)
    def test_markov_draw_count(self):
        self.assertEqual(draws_for_markov(1,.125,.25),256)
    def test_single_key(self):
        s=np.array([[.6,.8]]);I=np.eye(2)
        y,info=guo_sampled_row(s,0,I,I,I,1.,1.,32,np.random.default_rng(2))
        np.testing.assert_allclose(y,s[0],atol=1e-12)

if __name__=='__main__':unittest.main()
