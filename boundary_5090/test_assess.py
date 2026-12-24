"""Check scoring and precision on small CPU datasets."""
import unittest

import numpy as np
import torch

from assess import metric, score, stress, locate
from design import controls, SEEDS, GROUPS, jobs
from laws import build, Law
from study import signature


class EvaluationTests(unittest.TestCase):
    def test_counts_and_masks(self):
        logits = torch.tensor([[[0.,1.],[2.,1.]],[[1.,3.],[5.,2.]]])
        y = torch.tensor([[1,0],[0,0]])
        mask = torch.tensor([[True,True],[True,False]])
        m = metric(logits,y,logits.flip(-1),mask).numpy()
        np.testing.assert_allclose(m[:,[1,3]],[[2,2],[0,1]])
        np.testing.assert_allclose(m[:,0],[2*np.log1p(np.exp(-1)),np.log1p(np.exp(2))],rtol=1e-6)
        np.testing.assert_allclose(m[:,2],[2*np.tanh(.5),np.tanh(1)],rtol=1e-6)

    @torch.inference_mode()
    def test_aggregates(self):
        torch.manual_seed(781)
        model = build("lm","d06w256","R1")
        x = torch.randint(8192,(4,8))
        mask = torch.arange(8)[None,:]<torch.tensor([8,8,5,4])[:,None]
        scores,sizes,probe = score(model,"R1",(x,x,mask,np.array([0,1,0,1]),[8,8,5,4]),8,True)
        np.testing.assert_array_equal(sizes,[13,12])
        self.assertEqual(probe.shape,(6,4,4,8))
        np.testing.assert_allclose(probe[...,0],1,atol=5e-6)
        self.assertEqual(scores.shape,(3,2,4))
        loss = torch.nn.functional.cross_entropy(model(x,Law("R1"))[mask],x[mask],reduction="sum")
        self.assertAlmostEqual(scores[0,:,0].sum(),float(loss),places=4)

    @torch.inference_mode()
    def test_stress(self):
        torch.manual_seed(71)
        x,y = torch.randint(512,(8,16)),torch.randint(16,(8,))
        model = build("paired","small","SSgain")
        from unittest.mock import patch
        from contextlib import nullcontext
        original = torch.autocast
        with patch("torch.autocast",side_effect=lambda d,**k: nullcontext() if d=="cuda" else original(d,**k)):
            labels,a = stress(model,"SSgain",(x,y),"aligned")
        self.assertEqual(len(labels),27)
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(a[labels.index("fp32"),2],1e-5)

    def test_layout(self):
        work = list(controls())+[j for g in GROUPS for j in jobs(g)]
        self.assertEqual(len({locate(j,s) for j in work for s in SEEDS}),246)
        self.assertEqual(len(signature()),64)


if __name__=="__main__":
    unittest.main()
