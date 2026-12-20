import unittest, os, hashlib, sys
import numpy as np, pandas as pd
from analyze import D,HERE as H
def frame(key):return pd.read_csv(D/(key+'.csv'))
class Study(unittest.TestCase):
    def test_disjoint_digest_set(self):
        a=frame('anchors')
        self.assertEqual(a.doc.nunique(),64);self.assertEqual(a.article_sha256.nunique(),64)
        for name in ('rows','quality','native','encoding','hybrid'):
            for model,g in frame(name).groupby('model'):
                self.assertEqual(set(g.doc),set(a.doc))
    def test_paired_logits(self):
        a=frame('integrity')
        self.assertLess(a.native_max_logprob_error.max(),5e-4)
        self.assertLess(a.inverse_error.max(),1e-7)
    def test_heldout_policy(self):
        z=frame('quality')
        self.assertEqual(len(z),384)
        self.assertTrue((z.groupby(['model','policy']).doc.nunique()==64).all())
        self.assertEqual(set(z.policy),{'top64','top128','t0.925'})
    def test_ranking(self):
        d=frame('heads')
        self.assertEqual(len(d),558)
        for m,g in d.groupby('model'):
            vals=g[['base','diag','balanced']]
            self.assertTrue(g.choice.eq(vals.idxmin(axis=1)).all())
            self.assertTrue(vals.min(axis=1).is_monotonic_decreasing)
    def test_score_invariance(self):
        d=frame('rows')
        self.assertLess(d.tv_error.max(),1e-7)
        self.assertTrue((d.balanced_B+1e-7>=d.max_abs_score).all())
        self.assertTrue((d.lo<=d.exact_Z_log+1e-8).all())
    def test_rounded_loader(self):
        e=frame('encoding')
        self.assertEqual(len(e),576)
        self.assertTrue((e.error<=e['bound']+1e-8).all())
        self.assertLessEqual(e['bound'].max(),.001/4+1e-9)
        self.assertLess(e.state_l2.max(),.001)
        self.assertLess(e.direct_l2.max(),8*np.pi/2**26)
    def test_controlled_signal(self):
        c=frame('circuits');self.assertEqual(len(c),6)
        self.assertTrue((c.ry==2*7*c.bits+126).all())
        self.assertTrue((c[c.bits==26].ccx==8552).all())
    def test_failure_record(self):
        p=frame('precision_summary')
        self.assertEqual(p.rows.sum(),35712)
        self.assertTrue((p.row_gate.eq('FAIL')==p.rows_above_0p001.gt(0)).all())
        self.assertEqual(p.query("model=='pythia'").row_gate.iloc[0],'FAIL')
    def test_quality_summary(self):
        d=frame('quality_summary');self.assertEqual(len(d),6)
        self.assertTrue((d.passes_means==((d.tv<=.05)&(d.delta<=.10))).all())
        self.assertTrue((d.passes_marginal_limits==((d.tv_hi<=.05)&(d.delta_hi<=.10))).all())
    def test_price_mix(self):
        h=frame('hybrid')
        self.assertEqual(len(h),1536)
        for k,g in h.groupby(['model','doc']):
            self.assertEqual(len(g),8)
            self.assertTrue(g.log_remaining.dropna().is_monotonic_decreasing)
            self.assertTrue(np.isnan(g.log_remaining.iloc[-1]))
            self.assertTrue((g.direct_Ry==255*g.direct).all())
            self.assertTrue((g.direct_CX==254*g.direct).all())
            self.assertTrue((g.direct_score_macs==16384*g.direct).all())
            self.assertTrue((g.direct+g.remaining_base+g.remaining_diag+g.remaining_balanced==g.direct.max()).all())
    def test_native_supplement(self):
        n=frame('native')
        self.assertEqual(len(n),192)
        self.assertLess(n.tv_encoding.max(),1e-7)
        self.assertTrue((np.diff(n[['selected_total','direct_1','direct_4','direct_8','direct_16','direct_32']].values,axis=1)<=1e-8).all())
    def test_html(self):
        s=(H/'Phase11C.html').read_text()
        self.assertNotIn('@@',s)
        self.assertEqual(s.count('direct_heads":'),24)
        self.assertIn('<svg',s)
if __name__=='__main__':unittest.main(verbosity=2)
