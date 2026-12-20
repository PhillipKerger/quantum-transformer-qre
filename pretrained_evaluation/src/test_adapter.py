import unittest
import torch
from transformers import GPT2Config,GPT2LMHeadModel
from gpt2_adapter import FrozenGPT2,head_weight_bound_sq,guo_denominator,apply_attention
from experiment_data import parse_articles,choose_anchors

class TestAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.manual_seed(5)
        cls.m=GPT2LMHeadModel(GPT2Config(vocab_size=31,n_positions=16,n_embd=12,n_head=3,n_layer=2,attn_pdrop=0,resid_pdrop=0,embd_pdrop=0,attn_implementation='eager')).eval()
        cls.m.config._attn_implementation='eager';cls.adapter=FrozenGPT2(cls.m)
    def test_a_matches_stock(self):
        r=self.adapter.validate_parity(torch.tensor([[1,2,3,4],[8,7,6,5]]));self.assertTrue(r['passed']);self.assertTrue(r['top1_equal'])
    def test_affine_scale_valid(self):
        attn=self.m.transformer.h[0].attn
        x=torch.randn(2,7,12);q,k,v=attn.c_attn(x).split(12,-1);q,k,v=(u.reshape(2,7,3,4).transpose(1,2) for u in (q,k,v))
        den=guo_denominator(x,attn);z=(q@k.transpose(-1,-2))/den[...,None,None];self.assertLessEqual(float(z.abs().max()),1.)
        self.assertTrue(torch.all(head_weight_bound_sq(attn,'shared')>=head_weight_bound_sq(attn,'headwise')))
    def test_c_prefix_mean(self):
        x=torch.randn(1,6,12);attn=self.m.transformer.h[0].attn;q,k,v=attn.c_attn(x).split(12,-1);q,k,v=(u.reshape(1,6,3,4).transpose(1,2) for u in (q,k,v))
        c,_=apply_attention(q,k,v,x,attn,'C');expected=torch.stack([v[:,:,:j+1,:].mean(dim=-2) for j in range(6)],dim=-2);torch.testing.assert_close(c,expected)
    def test_singleton_identical(self):
        y=[self.adapter.forward(torch.tensor([[2]]),m)['logits'] for m in 'ABC'];torch.testing.assert_close(y[0],y[1]);torch.testing.assert_close(y[1],y[2])
    def test_b_no_earlier_logits(self):
        with self.assertRaises(ValueError):self.adapter.forward(torch.tensor([[1,2]]),'B',all_logits=True)
    def test_b_tv_bound(self):
        self.adapter.forward(torch.tensor([[1,2,3,4,5]]),'B',diagnostics=True)
    def test_articles_and_pairing(self):
        docs=parse_articles(['junk',' = Foo = ','hello',' = = More = = ','world',' = Bar = ','end']);self.assertEqual(len(docs),2);self.assertIn('More',docs[0][1]);
        rows,n=choose_anchors([('a',list(range(15))),('b',list(range(30)))],8,2,1);self.assertEqual(n,2);self.assertEqual(len({r['document_index'] for r in rows}),2)
        for r in rows:self.assertEqual(r['target'],r['ids'][-1]+1);self.assertEqual(len(r['ids']),8)

if __name__=='__main__':unittest.main()
