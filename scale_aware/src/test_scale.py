import unittest
import math
import numpy as np
import pandas as pd
from scale_cost import estimate,degree,log_aa,smooth_qsvt
from verify_polys import cheb,taylor
from smooth import jackson_coeff
from access import load_charge
from study import OUT

class ScaleTests(unittest.TestCase):
    def test_analytic_tails(self):
        x=np.linspace(-1,1,1001)
        for s in [.01,.5,8.,80.,256.]:
            for tol in [.01,1e-6,1e-10]:
                dt=int(degree(s,np.log(tol),'Taylor'))
                dc=int(degree(s,np.log(tol),'Chebyshev'))
                y=np.exp(s*(x-1))
                self.assertLess(max(abs(np.polynomial.polynomial.polyval(x,taylor(s,dt))-y)),tol+1e-12)
                self.assertLess(max(abs(np.polynomial.chebyshev.chebval(x,cheb(s,dc))-y)),tol+1e-12)
                self.assertLessEqual(sum(abs(cheb(s,dc))),1+2e-14)
    def test_baseline_constant(self):
        c=estimate(256,1.,np.log(256))
        self.assertAlmostEqual(10**c['log10_C'],16+math.exp(.5)-1)
        self.assertAlmostEqual(10**c['log10_success'],256/(16+math.exp(.5)-1)**2)
    def test_qsvt_reference(self):
        g=estimate(64,1,np.log(64),route='QSVT')
        self.assertAlmostEqual(10**g['log10_success'],1/(4*math.e))
    def test_distribution_invariance(self):
        z=np.array([1.,-2.,.25,-1.])
        def from_range(z):
            lz=np.logaddexp.reduce(z)
            return estimate(4,np.ptp(z)/2,lz-(z.max()+z.min())/2,route='QSVT',direct=True)
        a=from_range(z)
        self.assertAlmostEqual(a['log10_success'],from_range(z+900)['log10_success'])
        self.assertAlmostEqual(10**a['log10_success'],np.exp(z-z.max()).mean()/4)
    def test_stress_finiteness(self):
        for route in ['QSVT','LCU']:
            m=estimate(2048,1e8,math.log(2048),1e-6,route)
            self.assertTrue(all(np.isfinite(v) for v in m.values()))
            self.assertLess(m['log10_success'],-1e7)
    def test_restricted_lcu(self):
        z=np.array([-1.2,1.25,-.4,1.])
        b=2048.;r=1.3
        m=estimate(4,b,np.logaddexp.reduce(z),radius=r)
        d=int(m['degree'])
        c=2+sum((b/2)**k/math.factorial(k) for k in range(1,d+1))
        self.assertAlmostEqual(np.log10(c),m['log10_C'])
        p=np.polynomial.polynomial.polyval(z/r,taylor(r/2,d))
        self.assertLess(max(abs(p-np.exp((z-r)/2))),10**m['log10_tol'])
    def test_fixed_width(self):
        eps=1e-3
        for a in [.0002,.03,.33,.99,1.]:
            k=round(np.exp(log_aa(np.log(a),eps,'fixed')))
            self.assertTrue(k%2)
            self.assertLessEqual(np.tanh(np.arccosh(4/eps)/k),a+1e-12)
            if k>1:self.assertGreater(np.tanh(np.arccosh(4/eps)/(k-2)),a-1e-12)
    def test_exact_attenuation(self):
        for a in [.001,.05,.51,.99,1.]:
            k=round(np.exp(log_aa(np.log(a),1e-3,'known')))
            a0=np.sin(np.pi/(2*k))
            self.assertLessEqual(a0,a+1e-12)
            self.assertAlmostEqual(np.sin(k*np.arcsin(a0)),1.)
    def test_invalid_bounds(self):
        for args in [(63,1,1),(64,-1,1),(64,1,100)]:
            with self.assertRaises(ValueError):estimate(*args)
        with self.assertRaises(ValueError):estimate(64,10,4.,direct=True)
        with self.assertRaises(ValueError):estimate(64,1,4.,radius=2)
    def test_smoothed_extension(self):
        x=np.linspace(-1,1,2001)
        c=jackson_coeff(6,2,64)
        p=np.polynomial.chebyshev.chebval(x,c)
        self.assertLessEqual(np.max(abs(p/4)),.5)
        mask=6*x<=2
        self.assertLess(np.max(abs(p[mask]-np.exp(3*x[mask]-1))),3*np.pi**2*12/(8*64**2))
        m=smooth_qsvt(256,1000.,5.,10.)
        self.assertAlmostEqual(10**m['log10_success'],math.exp(-5)/(16*256))
    def test_precision_cost(self):
        for r in ['QSVT','LCU']:
            a=estimate(256,64.,4.,1e-2,r)
            b=estimate(256,64.,4.,1e-6,r)
            self.assertGreaterEqual(b['degree'],a['degree'])
            self.assertGreaterEqual(b['log10_calls_fixed'],a['log10_calls_fixed'])
    def test_access_tracks(self):
        for shape in [(256,769),(769,64)]:
            a,b,c=[load_charge(*shape,33,t) for t in ['A0','A1','B']]
            self.assertEqual(a,(0,0,0))
            self.assertGreater(c[0],b[0])
            self.assertGreater(b[1],0)
    def test_actual_rows(self):
        for kind,num in [('distil',1440),('gpt2',2880)]:
            g=pd.read_csv(OUT/f'rows_{kind}.csv').query('condition=="useful" and n==256')
            z=np.load(OUT/f'useful_scores_{kind}.npz')['z'].reshape(num,256)
            np.testing.assert_allclose(np.logaddexp.reduce(z,axis=1),g.logZ,atol=1e-9)
            np.testing.assert_allclose(np.linalg.norm(z-z.mean(1,keepdims=True),axis=1),g.centered_l2)
            self.assertTrue((g.centered_l2>1).all())
            self.assertTrue((g.overlap_raw>=np.abs(z).max(1)-1e-5).all())
    def test_prior_validation(self):
        s=pd.read_csv(OUT/'operating_points.csv')
        a=s.query('Z_source=="lower_bound"')
        b=s.query('Z_source=="observed"')
        self.assertTrue(np.all(a.log10_calls_fixed_p50.to_numpy()>=b.log10_calls_fixed_p50.to_numpy()-1e-9))
if __name__=='__main__':unittest.main()
