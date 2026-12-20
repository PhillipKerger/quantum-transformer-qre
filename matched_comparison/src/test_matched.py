import unittest
from common import *
from row_contracts import shots,threshold
from selection import *
from selection_light import selected
from poly import trunc
from scipy.special import ive
from numpy.polynomial.chebyshev import chebval
CF=ROOT/'cross_family'
EXT=CF/'results'
def obj(p):return json.loads(p.read_text())
class Audit(unittest.TestCase):
    def test_prior(self):
        for name in ['pretrained_evaluation','normalization_sensitivity','scale_aware','centered_key']:
            f=ROOT.parent/name
            for x in obj(f/'manifest.json')['files']:
                self.assertEqual(digest(f/x['path']),x['sha256'],x['path'])
    def test_disjoint(self):
        a=read('anchors.json')
        self.assertEqual([sum(x['split']==s for x in a) for s in ['design','validation','test']],[20,20,18])
        self.assertEqual(len({x['doc'] for x in a}),58)
        self.assertEqual(len({x['prefix_sha256'] for x in a}),58)
    def test_lock(self):
        l=read('locked.json')
        self.assertEqual(l['protocol'],digest(ROOT/'protocol.json'))
        self.assertEqual(l['summary'],digest(OUT/'summary_validation.csv'))
        f=pd.read_csv(OUT/'summary_validation.csv')
        self.assertEqual([r['candidate'] for r in choose(f)],[r['candidate'] for r in l['choices']])
    def test_test_only_locked(self):
        for k in MODELS:
            d=pd.read_csv(OUT/f'pred_{k}_test.csv')
            names={x['candidate'] for x in read('locked.json')['choices'] if x['model']==k}|{'t1.0'}
            self.assertEqual(set(d.candidate),names)
            self.assertTrue((d.groupby('candidate').doc.nunique()==18).all())
            self.assertTrue((d[d.candidate=='t1.0'].tv==0).all())
    def test_native_cache(self):
        for k in MODELS:
            for s in ['validation','test']:
                d=pd.read_csv(OUT/f'parity_{k}_{s}.csv')
                self.assertLess(d.cache_max_tv.max(),.0002)
                self.assertLess(d.native_hf_max_logit.max(),.001)
    def test_shots_and_threshold(self):
        self.assertEqual(shots(256,.001,.01),(787038,15625))
        self.assertEqual(shots(256,.001,.05)[1],435)
        self.assertRaises(ValueError,shots,256,.001,.002)
        self.assertAlmostEqual(threshold(9,100,1,0,0),13)
    def test_direct(self):
        d=pd.read_csv(OUT/'direct_state.csv')
        self.assertEqual(len(d),96)
        self.assertLess(d.l2.max(),8*math.pi/2**26)
        self.assertTrue((d.tv<=d.l2+1e-12).all())
    def test_reference(self):
        for k in MODELS:
            p=pd.read_csv(OUT/f'pred_{k}_validation.csv')
            for entry in obj(CK/f'results/checks_{k}.json')['conditions']:
                if entry['split']=='heldout' and entry['n']==256:
                    self.assertAlmostEqual(p[p.candidate=='t'+str(float(entry['t']))].nll.mean(),entry['nll'],places=4)
    def test_numerics(self):
        for s,d in [(1.5,8),(7,16),(21,32)]:
            x=np.linspace(-1,1,256)
            coeff=2*ive(np.arange(d+1),s);coeff[0]/=2
            np.testing.assert_allclose(trunc(x,s,d),chebval(x,coeff),atol=5e-14)
        self.assertLess(pd.read_csv(OUT/'multiprecision.csv').component_scaled_error.max(),1e-9)
    def test_cost(self):
        self.assertAlmostEqual(logsum([4000,4000]),4000+np.log10(2))
        d=pd.read_csv(OUT/'document_cost_test.csv')
        self.assertTrue((d.log10_total>=d.log10_row_med).all())
        self.assertTrue((d.log10_total>=d.log10_total_oracleZ-1e-8).all())
        self.assertTrue((d.largest_share<=1+1e-10).all())
    def test_macs(self):
        self.assertEqual(macs('top',128,12),int(.75*macs('tau',1.,12)))
        self.assertEqual(macs('win',16,6),6*768*40)
        self.assertIsNone(macs('SS',1,6))
    def test_replay(self):
        d=pd.read_csv(OUT/'replay_summary.csv')
        self.assertTrue((d.n_documents==18).all())
        self.assertEqual(len(d),14)
        self.assertTrue((d.max_state_l2.dropna()<=d[d.max_state_l2.notna()].eps).all())
        self.assertTrue((d[d.method=='rounded_poly'].tv_change<.0001).all())
    def test_routing(self):
        d=pd.read_csv(OUT/'hybrid_routing.csv')
        for key,g in d.groupby(['model','candidate']):
            self.assertTrue(g.log10_remaining_CCX_med.dropna().is_monotonic_decreasing)
            self.assertEqual(g.iloc[-1].direct_heads,g.iloc[-1].total_heads)
    def test_cross_sources(self):
        a=obj(EXT/'anchors.json')
        self.assertEqual(len(set(d['article_sha256'] for d in a)),64)
        self.assertTrue(all(len(d['models'])==3 for d in a))
        self.assertEqual(sum(d['verified_upstream'] for d in obj(EXT/'assets.json')),5)
        self.assertEqual(len(obj(EXT/'smoke.json')),3)
    def test_transfer(self):
        f=pd.read_csv(EXT/'calibration.csv');g=pd.read_csv(EXT/'news.csv')
        self.assertLess(max(g.native_max_abs_error.max(),f.native_max_abs_error.max()),.0005)
        self.assertEqual(len(f),33);self.assertEqual(len(g),15)
        lock=obj(EXT/'locked.json')
        self.assertEqual(lock['protocol'],digest(CF/'protocol.json'))
        self.assertEqual(lock['calibration'],digest(EXT/'calibration.csv'))
        for k,choices in lock['choices'].items():
            a=f[(f.model==k)&(f.tv<=.05)&(f.delta<=.10)]
            b=a[(a.candidate=='t1.0')|a.candidate.str.startswith('top')]
            self.assertEqual(choices['classical'],b.sort_values(['macs','tv']).candidate.iloc[0])
            self.assertEqual(choices['centered'],a.sort_values(['log10_total','tv']).candidate.iloc[0])
    def test_scale_audit(self):
        a=pd.read_csv(EXT/'worst_head.csv')
        self.assertEqual(len(a),96)
        self.assertLess(a.log10_formula_difference.max(),1e-8)
        self.assertTrue((a.logZ+1e-8>=a.lower).all())
        self.assertTrue((a.B+1e-8>=a.score_maxabs).all())
        # Keep the original 1e-3 gate as a reported experimental result. Test its provenance separately.
        q=pd.read_csv(EXT/'precision_summary.csv').set_index('model')
        self.assertLess(a.max_shift_tv.max(),1e-9)
        for m,g in a.groupby('model'):
            self.assertEqual(q.loc[m,'row_precision_gate'],'PASS' if g.max_native_row_tv.max()<.001 else 'FAIL')
            self.assertEqual(q.loc[m,'row_tv_violations'],g.rows_above_eps.sum())
        np.testing.assert_allclose(a.qnorm*a.key_radius,a.B,rtol=1e-12)
    def test_precision_control(self):
        d=pd.read_csv(EXT/'precision_check.csv')
        self.assertEqual(len(d),96)
        self.assertTrue(np.isfinite(d.select_dtypes('number')).all().all())
        for m,g in d.groupby('model'):
            a=pd.read_csv(EXT/f'{m}_news.csv')
            p=g.merge(a,on=['model','candidate','doc'],validate='one_to_one')
            self.assertEqual(len(p),32)
            np.testing.assert_allclose(p.tv32,p.tv,atol=1e-6)
            np.testing.assert_allclose(p.delta32,p.delta,atol=1e-5)
if __name__=='__main__':unittest.main()
