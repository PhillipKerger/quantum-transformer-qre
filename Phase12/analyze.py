from pathlib import Path
import numpy as np, csv, math
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
D=Path(__file__).resolve().parent; out=D/'results'
def save(name,rows):
 with (out/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
models=['pythia','opt','smol'];ns=[256,512,1024]
plt.rcParams.update({'text.color':'#12344b','axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'font.size':10,'pdf.fonttype':42})
colors=['#006c77','#275598','#b64e2a']
def finish(fig,name):
 fig.savefig(out/(name+'.png'),dpi=125);pdf.savefig(fig);plt.close(fig)
def access():
 data=[]
 for n in ns:
  for rho in [0,.25,.5,.75,1]:
   M=n**rho
   for T in [1,4,16,64,256,1024]:
    for b,u,o in [(0,0,0),(n,0,0),(n,1,1),(4*n,1,1)]:
     data.append(dict(N=n,R_over_logN=rho,M=M,reuse=T,extra_build=b,extra_update=u,extra_output=o,unit_proxy_break_even=(M-b/T-u-o)/math.sqrt(M),finite_exclusion=min(n,math.ceil(32768*M))/math.ceil(math.sqrt(n/math.ceil(n/M))/6)))
 save('access',data)
 rows=[]
 for k in (1,64,435,15625):
  for T in [1,4,16,64,256,1024]:
   for b,u,o in [(0,0,0),(1,0,0),(1,.01,.01)]:
    for r in list(csv.DictReader((D/'inputs/floors.csv').open()))[:3]:
     n=int(r['n']);A=int(r['classic_vector_ops']);C=int(r['min_loader_ccx'])
     rows.append(dict(N=n,K=k,T=T,build_over_A=b,update_over_A=u,output_over_A=o,A=A,C=C,exclude_at_or_above=max(0,(1-b/T-u-o)*A/(k*C))))
 save('fixed_schedule',rows)
 # Growing contexts. Values apply only at the three priced lengths.
 save('growing',[dict(K=k,sum_A=sum(r['A'] for r in rows if r['K']==k and r['T']==1 and r['build_over_A']==0),sum_KC=k*sum(r['C'] for r in rows if r['K']==k and r['T']==1 and r['build_over_A']==0)) for k in (1,435)])
 fig,ax=plt.subplots(1,2,figsize=(11,5.5));fig.subplots_adjust(bottom=.23,top=.76,wspace=.32,left=.08,right=.965)
 fig.suptitle('When does access overhead absorb the query savings?',fontsize=16,fontweight='bold',y=.95)
 for j,n in enumerate(ns):
  ts=np.geomspace(1,1024,200)
  ax[0].plot(ts,(n-n/ts-2)/math.sqrt(n),label=f'N = {n}',color=colors[j],lw=2)
  rr=[r for r in rows if r['N']==n and r['K']==435 and r['update_over_A']==.01]
  ax[1].plot([r['T'] for r in rr],[r['exclude_at_or_above']*1e3 for r in rr],marker='o',color=colors[j],lw=2)
 for a in ax:
  a.set_xscale('log',base=2);a.set_xticks([1,4,16,64,256,1024],['1','4','16','64','256','1024']);a.set_xlabel('Queries sharing one build (T)');a.grid(alpha=.18)
 ax[0].legend(frameon=False);ax[0].set_title('Ideal calls · illustrative boundary');ax[1].set_title('Fixed schedule · sufficient exclusion')
 ax[0].set_ylabel('Coherent / classical lookup price');ax[1].set_ylabel('CCX / scalar price  (× 0.001)')
 fig.text(.06,.065,'Left: unit constants, M = N, extra cost N/T + 2 in classical calls.  Right: 435 preparations, extra cost A/T + 0.02A in scalar units.\nAt or above each line the corresponding cost model gives no strict savings. Below the right line the bound is inconclusive.',fontsize=9)
 finish(fig,'boundary')
def stress():
 rng=np.random.default_rng(1222);rows=[]
 for n in ns:
  for r in [2,8,32,64]:
   ids=np.arange(n)%r; rng.shuffle(ids)
   v=rng.normal(size=(n,8));v/=np.linalg.norm(v,axis=1,keepdims=True)
   sums=np.zeros((r,8));np.add.at(sums,ids,v)
   counts=np.bincount(ids);w=np.where(ids==0,n,1);p=w/w.sum()
   ref=p@v;group=np.ones(r);group[0]=n
   exact=group@sums/(group@counts)
   idx=np.argsort(-w,kind='stable')[:64];top=w[idx]@v[idx]/w[idx].sum()
   var=1-ref@ref
   ev=np.array([n/r*(n-1+r)]+[n/r*(n-1)]*(r-1))
   core=np.ones((r,r))+(n-1)*np.eye(r)
   # Nyström with a representative from each class, then omit the queried class.
   def nys(landmarks):
    line=core[0,landmarks]@np.linalg.solve(core[np.ix_(landmarks,landmarks)],core[landmarks,:])
    return line@sums/(line@counts)
   full=nys(np.arange(r));miss=nys(np.arange(1,r))
   rows.append(dict(N=n,rank=r,stat_dim_lambda1=sum(2*ev/(2*ev+1)),nystrom_full_l2=np.linalg.norm(full-ref),nystrom_miss_l2=np.linalg.norm(miss-ref),group_l2=np.linalg.norm(exact-ref),top64_l2=np.linalg.norm(top-ref),rejection_G=n*p.max(),iid_RMS435=np.sqrt(var/435),group_build_rows=n,group_query_scores=r,append_known_class=1))
 save('structured',rows)
def replay():
 allrows=[];heads=[];prec=[]
 for n in ns:
  z=np.load(out/f'precision_{n}.npz')
  prec.append(dict(n=n,rows=z['rows'].size,over_001=int((z['rows']>.001).sum()),max_row=z['rows'].max(),mean_prediction_TV=z['tv'].mean(),max_prediction_TV=z['tv'].max(),flips=int(z['flip'].sum()),delta_NLL=z['delta'].mean()))
 save('precision',prec)
 fig,axes=plt.subplots(3,3,figsize=(11,10));fig.subplots_adjust(top=.89,bottom=.12,hspace=.42,wspace=.32)
 fig.suptitle('Observed concentration and lookup cost by attention head',fontsize=16,fontweight='bold',y=.97)
 for i,m in enumerate(models):
  for j,n in enumerate(ns):
   a=np.load(out/f'{m}_{n}.npz')['rows']
   old=np.load(D/f'inputs/{m}_{n}.npz')
   cost=old['cc'].reshape(a.shape[:-1])/1e6
   gapdiff=np.max(abs(old['gap'].reshape(a.shape[:-1])-a[...,6]))
   assert gapdiff<1e-6 and np.isfinite(a).all()
   def summary(x,c):
    R,hi,lz,u,g,lg,gap=x.reshape(-1,7).T
    return dict(model=m,N=n,rows=len(g),R50=np.median(R),R95=np.quantile(R,.95),frac_R_ge_lnN=np.mean(R>=math.log(n)),median_Npmax=np.median(g),median_pmax=np.median(g)/n,median_log10_G=np.median(lg)/math.log(10),frac_G_gt_N=np.mean(lg>math.log(n)),frac_sqrtG_gt_N=np.mean(lg>2*math.log(n)),median_log10_slack=np.median(u-hi)/math.log(10),median_log10_base_CCX=np.median(c),gap_fail=int(sum(gap>.001)))
   allrows.append(dict(**summary(a,cost),max_gap_difference=gapdiff))
   for l in range(a.shape[1]):
    for h in range(a.shape[2]):heads.append(dict(layer=l,head=h,**summary(a[:,l,h],cost[:,l,h])))
   ax=axes[i,j]
   points=ax.scatter(np.median(a[...,4],0).flatten()/n,np.median(cost,0).flatten(),c=np.repeat(np.linspace(0,1,a.shape[1]),a.shape[2]),cmap='viridis',s=13,alpha=.8)
   ax.set_yscale('log');ax.set_xlim(-.03,1.03);ax.grid(alpha=.15);ax.set_title(f'{m.upper()}   ·   N = {n}')
   if j==0:ax.set_ylabel('log₁₀ loader CCX')
   if i==2:ax.set_xlabel('Median largest weight')
 fig.text(.10,.035,'One point per layer and head, colored from early (purple) to late (yellow). Vertical axis uses logarithmic spacing.\nEach median covers 128 final positions. Costs use the original unbalanced Phase 11D loader estimates.',fontsize=9)
 finish(fig,'heads');save('head_summary',heads);save('model_summary',allrows)
 print('rows',sum(r['rows'] for r in allrows),'head groups',len(heads))
with PdfPages(D/'Figures.pdf') as pdf:
 access();stress()
 replay()
