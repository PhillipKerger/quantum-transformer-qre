import pathlib,sys,unittest,torch
from transformers import GPT2Config,GPT2LMHeadModel
from sensitivity_adapter import *
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'pretrained_evaluation'/'src'))
from gpt2_adapter import FrozenGPT2

class NormSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.manual_seed(9)
        cls.m=GPT2LMHeadModel(GPT2Config(vocab_size=31,n_positions=16,n_embd=12,n_head=3,n_layer=2,attn_pdrop=0,resid_pdrop=0,embd_pdrop=0,attn_implementation='eager')).eval()
        cls.m.config._attn_implementation='eager';cls.a=SensitivityGPT2(cls.m);cls.ids=torch.tensor([[1,2,3,4],[5,6,7,8]])
    def test_spectral_gram_matches_svd_both_shapes(self):
        for m in (torch.randn(2,4,9),torch.randn(3,9,4)):
            s=spectral_sq(m);ref=torch.linalg.svdvals(m.double())[...,0].square();torch.testing.assert_close(s,ref,rtol=2e-9,atol=1e-9)
    def test_affine_factors(self):
        x=torch.randn(3,5,12);self.assertTrue((input_scale_sq(x,'S')<=input_scale_sq(x,'F')).all());w=self.a.weights[0];self.assertTrue((w['S']<=w['F']).all())
    def test_native_parity(self):
        ref=self.m(self.ids,use_cache=False).logits;got,_,_=self.a.forward(self.ids,t=1.,all_logits=True);torch.testing.assert_close(got,ref,atol=2e-5,rtol=1e-5)
    def test_mean_and_previous_frobenius(self):
        old=FrozenGPT2(self.m)
        for mode,t,prior in [('tau',0.,'C'),('FF',1.,'B')]:
            got,_,_=self.a.forward(self.ids,mode,t=t);ref=old.forward(self.ids,prior)['logits'];torch.testing.assert_close(got,ref,atol=2e-5,rtol=1e-5)
    def test_all_norm_modes_bound(self):
        for mode in NORM_MODES:
            _,_,r=self.a.forward(self.ids,mode)
            self.assertTrue(all(torch.all(d['score_row_l2']<=1.00001) for d in r))
            self.assertTrue(all((d['denominator']>0).all() for d in r))
    def test_singleton(self):
        i=self.ids[:,:1];ref=self.a.forward(i,t=1.)[0]
        for mode,t in [('tau',0.),('tau',.1)]+[(m,1.) for m in NORM_MODES]:torch.testing.assert_close(ref,self.a.forward(i,mode,t)[0],atol=2e-5,rtol=1e-5)
    def test_batch_matches_separate(self):
        b=self.a.forward(self.ids,'SS')[0];a=torch.cat([self.a.forward(row[None,:],'SS')[0] for row in self.ids]);torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-5)
    def test_no_earlier_logits_for_norm(self):
        with self.assertRaises(ValueError):self.a.forward(self.ids,'SS',all_logits=True)

if __name__=='__main__':unittest.main()
