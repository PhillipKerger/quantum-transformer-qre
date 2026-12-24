"""Independent, CPU-only attention and training-grid tests."""
import unittest

import torch

from design import ESCAPE, RADII, BASE, GROUPS, SEEDS, controls, jobs, identifier
from laws import Law, build, centered, guard_linear
from decoder import Decoder
from train import digest


class Laws(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7331)
        self.x = torch.randn(2,8,128,dtype=torch.float64)
        self.q,self.k,self.v = torch.randn(3,2,4,8,32,dtype=torch.float64,requires_grad=True).unbind(0)
        self.w = build("paired","small","FF").double().layers[0].qkv.weight
        self.count = torch.arange(1,9,dtype=torch.float64)[:,None]

    def test_prefix_reference(self):
        for code in ("FF","SS","standard",*RADII,*ESCAPE):
            model = build("paired","small",code).double()
            if code in ESCAPE:
                with torch.no_grad():
                    model.log_gain.uniform_(-1,1)
            w = model.layers[0].qkv.weight
            for kind in ("exact","taylor"):
                rows = []
                law = Law(code,kind,probe=lambda z,*a: rows.append(z)).bind(model)
                args = (self.x,w,self.q,self.k,self.v,self.count)
                y = law(*args)
                if kind=="exact" and code in ESCAPE:
                    torch.testing.assert_close(y,Law(code,"naive").bind(model)(*args),atol=1e-12,rtol=1e-12)
                for t in range(1,9):
                    z = rows[0][:,:,t-1,:t]
                    if code in RADII and kind=="exact":
                        q = self.q[:,:,t-1]
                        k = self.k[:,:,:t]
                        r = (q.unsqueeze(2)*k).sum(-1)
                        torch.testing.assert_close(z,torch.nn.functional.normalize(r,dim=-1)*RADII[code])
                    if kind=="taylor" and t>1:
                        a = 1+z
                        self.assertGreaterEqual(a.min().item(),-1e-14)
                        p = a/a.sum(-1,True)
                    else:
                        p = z.softmax(-1)
                    if code in ESCAPE:
                        p = p-(p.roll(1,1) if code=="SSdiff" else 1/t)
                        p = p * model.log_gain[:4].exp()[None,:,None]
                        if code.endswith(("gain","diff")):
                            p = p*t**2
                    ref = (p[...,None]*self.v[:,:,:t]).sum(-2)
                    torch.testing.assert_close(y[:,:,t-1],ref,rtol=1e-10,atol=1e-12)

    def test_backward_and_mask(self):
        for code in (*ESCAPE,"R1","R32","SS"):
            model = build("paired","small",code).double()
            w = model.layers[0].qkv.weight
            x = self.x.clone().requires_grad_()
            q,k,v = (u.detach().requires_grad_() for u in (self.q,self.k,self.v))
            out = Law(code).bind(model)(x,w,q,k,v,self.count)
            out[:,:,:4].square().sum().backward()
            for a in (q,k,v):
                self.assertTrue(torch.isfinite(a.grad).all())
                self.assertEqual(a.grad[:,:,4:].abs().max().item(),0)
            if x.grad is not None:
                self.assertEqual(x.grad[:,4:].abs().max().item(),0)
            if code in ESCAPE:
                self.assertGreater(model.log_gain.grad[:4].abs().min().item(),0)
            model(torch.randint(512,(2,64)),Law(code).bind(model)).square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_edge_cases(self):
        z = torch.tensor([[-1.,0.],[0.,0.]])
        for linear in (False,True):
            torch.testing.assert_close(centered(z,self.count[:2].float(),linear),torch.zeros_like(z))
        q = torch.zeros_like(self.q,requires_grad=True)
        y = Law("R1")(self.x,self.w,q,self.k,self.v,self.count)
        torch.testing.assert_close(y,self.v.cumsum(2)/self.count)
        y.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertGreater(guard_linear(-100*z.abs()).min().item(),-1)

    def test_grid_and_initialization(self):
        keys = [identifier(job,seed) for group in GROUPS for job in jobs(group) for seed in SEEDS]
        self.assertEqual(len(set(keys)),198)
        self.assertTrue(set(keys).isdisjoint(identifier(j,s) for j in controls() for s in SEEDS))
        torch.manual_seed(1701)
        before = digest(Decoder("lm"))
        torch.manual_seed(1701)
        self.assertEqual(digest(build("lm",BASE,"R1")),before)


if __name__=="__main__":
    unittest.main()
