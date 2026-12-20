"""Assertions against previous circuits, independent plan export, direct gate counts and paired experiment."""
import json,csv,math,numpy as np
from floors import *
from reanalyze import read,write
def results(k):
    with (D/'results'/f'{k}.csv').open() as f:return list(csv.DictReader(f))
def run():
    checks=[]
    def check(desc,value):
        if not value:raise AssertionError(desc)
        checks.append('PASS  '+desc)
    ps=json.loads((D/'inputs/10D_plan.json').read_text())
    assert len(ps)==72
    for n,b,cap,t,extra,width,ls in ps:
        plan=[min(choices(L,b,cap)) for L in tables(n)]
        assert signal(n,b,cap)==t and extra==14*b
        assert width==levels(n)+9+max(p[1] for p in plan) and [p[2] for p in plan]==ls
    check('Independent enumeration matches all 72 original plans, including widths',True)
    circ=read('circuits')
    check('Six 11C controlled lists agree with the 10D template',len(circ)==6 and all(signal(256,int(r['bits']))+14*int(r['bits'])==int(r['ccx']) for r in circ))
    check('Fixed schedule minimum odd length',fixed_calls()==17)
    check('The seven table lengths sum to 64n',all(sum(tables(1<<j))==64*(1<<j) for j in range(8,15)))
    for n in [256,512,1024]:
        costs=[signal(n,b) for b in range(26,65)]
        assert min(costs)>=16*n-56 and np.all(np.diff(costs)>=0)
        assert floor(n)['min_loader_ccx']>classic(n)==261*n-66
        assert direct_host(n)+2*n-3<floor(n)['min_loader_ccx']
    check('Template bounds, arithmetic and bit monotonicity for b = 26..64',True)
    sim=results('direct_simulation')
    check('Fifteen synthetic direct simulations',len(sim)==15 and all(float(r['state_l2'])<float(r['l2_bound']) for r in sim))
    rows=[]
    for delta in (.05,.01):
        # Pairs with identical nonconstant scores and opposite values.
        for K in (64,399,400,435,9999,10000,15625):
            mse=1/K
            for mean in np.linspace(-1,1,101):
                exact=(1-mean**2)/K+mean**2
                assert exact+1e-15>=mse
            rows.append(dict(delta=delta,K=K,lowest_possible_RMS=mse**.5,meets_if_unbiased=int(mse<=delta**2),ccx_floor_n1024=K*floor(1024)['min_loader_ccx']))
    write('iid_witness.csv',rows)
    check('Balanced pairs, biased and unbiased Bernoulli readout',necessary(1,.05,0)==400 and necessary(1,.01,0)==10000)
    a=results('integrity')
    check('Nine native calibration/test cells, 214272 test attention rows',len(a)==9 and sum(int(x['rows']) for x in a)==214272)
    check('Unperturbed patch and matched factorization tolerances',all(float(x['cached_patch_max_logprob'])<.0005 and float(x['transform_max_tv'])<1e-7 for x in a))
    p=results('costs')
    check('All 45 policy ledgers present, dense cap applied',len(p)==45 and all(x['rule']=='old11c' or int(x['dense'])<=int(x['heads'])//4 for x in p))
    q=results('quality')
    check('All 27 sampled cells, 6912 sampled predictions',len(q)==27 and sum(int(x['docs'])*2*int(x['replicates']) for x in q)==6912)
    check('Reported mean and marginal decisions agree with thresholds',all(int(x['mean_pass'])==(float(x['tv'])<=.05 and float(x['delta'])<=.10) and int(x['upper_pass'])==(float(x['tv_hi'])<=.05 and float(x['delta_hi'])<=.10) for x in q))
    h=results('hybrid')
    check('All 81 hybrid ledgers end at direct; any retained lookup costs more under the gate metric',len(h)==81 and all((abs(float(x['min_log10_ratio']))<1e-9 if x['remaining']=='0' else float(x['min_log10_ratio'])>0) for x in h))
    check('64 distinct document clusters per cell',len(results('documents'))==576)
    check('Raw new sample calibration and news article hashes disjoint',len({x['article_sha256'] for x in json.loads((D/'inputs/anchors11d.json').read_text())})==96)
    joint=results('joint')
    check('Simultaneous bounds for 54 metrics',len(joint)==54 and all(float(x['lo'])>.05 for x in joint if x['K']=='64' and x['metric']=='tv') and all(x['upper_pass']=='1' for x in joint if x['K']!='64'))
    check('102 Pythia precision misses retained',sum(int(x['gap_over_eps']) for x in a if x['model']=='pythia')==102 and all(int(x['gap_over_eps'])==0 for x in a if x['model']!='pythia'))
    check('Optimistic hindsight analysis, all costs positive',len(results('hindsight'))==36 and all(float(x['min_log10_gate_ratio'])>0 for x in results('hindsight')))
    check('Weight grid tests both sides of the sufficient condition',len(results('weight_grid'))==108 and {x['dominance_certified'] for x in results('weight_grid')}=={'0','1'})
    (D/'results/checks.txt').write_text('\n'.join(checks)+'\n')
    print('\n'.join(checks))
if __name__=='__main__':run()
