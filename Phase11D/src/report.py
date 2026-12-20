"""Static tables and inline SVG. The break-even widget works offline."""
from pathlib import Path
import csv,json
from floors import D,floor
def table(name):
    with (D/'results'/f'{name}.csv').open() as f:return list(csv.DictReader(f))
names={'pythia':'Pythia-160M','opt':'OPT-125M','smol':'SmolLM2-135M'}
ns=[256,512,1024]
keys=[(m,n) for m in names for n in ns]
def mk(k):return k['model'],int(k['n'])
def tab(col,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in col)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(t)+'</td>' for t in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def fmt(z,w=3):
    x=float(z)
    return f'{x:.1e}' if 0<abs(x)<.5*10**(-w) else f'{x:.{w}f}'
q={(mk(r),int(r['K'])):r for r in table('quality')}
j={(mk(r),int(r['K']),r['metric']):r for r in table('joint')}
c={(mk(r),r['rule']):r for r in table('costs')}
delta={mk(r):r for r in table('paired_tail') if r['reference']=='cap_median'}
orac={mk(r):r for r in table('hindsight') if r['direct']=='32'}
f={n:floor(n) for n in ns}
def graph():
    x=lambda a:190+float(a)*5400
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="904" height="392" viewBox="0 0 904 392" role="img" aria-label="Mean predictive TV with joint bootstrap bands for nine model and length pairs"><rect width="904" height="392" fill="#ffffff"/><g font-family="sans-serif" font-size="13" fill="#243f52">']
    colors=['#af421d','#006d67','#5273b9']
    for i,K in enumerate([64,435,15625]):
        p=197+i*142
        svg.append(f'<circle cx="{p}" cy="20" r="5" fill="{colors[i]}"/><text x="{p+12}" y="25">K = {K:,}</text>')
    for t in [0,.02,.04,.05,.06,.08,.10,.12]:
        color='#a52d23' if t==.05 else '#cedbdf'
        svg.append(f'<path d="M{x(t)} 40V358" stroke="{color}" stroke-dasharray="4 3"/><text x="{x(t)}" y="380" text-anchor="middle">{t:.2f}</text>')
    for i,key in enumerate(keys):
        y=58+34*i;m,n=key
        if i%3==0:svg.append(f'<text x="8" y="{y+4}" font-weight="bold">{names[m]}</text>')
        if i in (3,6):svg.append(f'<path d="M8 {y-17}H879" stroke="#d0dbde"/>')
        svg.append(f'<text x="163" y="{y+4}" text-anchor="end">{n:,}</text>')
        for t,K in enumerate([64,435,15625]):
            r=j[key,K,'tv'];a,b=x(r['lo']),x(r['hi']);yy=y+7*(t-1)
            svg.append(f'<path d="M{a} {yy}H{b}" stroke="{colors[t]}" stroke-width="2.7"/><circle cx="{x(r["mean"])}" cy="{yy}" r="4" fill="{colors[t]}"/>')
    return ''.join(svg)+'</g></svg>'
def write():
    qa=[];cost=[];detail=[]
    for key in keys:
        m,n=key;r=q[key,435];a=c[key,'cap_tail'];v=delta[key]
        qa.append([names[m],n]+[fmt(q[key,k]['tv'],4) for k in (64,435,15625)]+[fmt(r['delta'],4),fmt(float(r['top1'])*100,1)+'%',fmt(j[key,435,'tv']['hi'],4)])
        cost.append([names[m],n,*[fmt(c[key,policy]['p95'],2) for policy in ['old11c','cap_median','cap_tail']],fmt(v['p95_change'],3),f"[{fmt(v['lo'])}, {fmt(v['hi'])}]",fmt(orac[key]['median_max2'],2)])
        detail.append([names[m],n,f"{a['dense']}/{a['heads']}",fmt(a['maps_MiB'],2),fmt(a['angle_table_MiB_peak'],2),f"{int(a['append_query_dense_macs']):,}",f"{int(a['group_dot_macs']):,}",fmt(a['median_degree'],0),a['max_degree']])
    comp=[[f'{n:,}',f"{f[n]['template_min_single']:,}",f"{f[n]['direct_state_gates']:,}",f"{f[n]['min_loader_ccx']:,}",f"{f[n]['classic_vector_ops']:,}",f"{435*f[n]['min_loader_ccx']:,}",fmt(435*f[n]['vector_ops_ratio'],1)] for n in ns]
    subs={'__BARS__':graph(),'__Q__':tab(['模型','长度','TV · 64','TV · 435','TV · 15,625','ΔNLL · 435','首选一致率 · 435','TV 联合上限 · 435'],qa),
    '__C__':tab(['模型','长度','11C 旧策略','限额中位数','限额尾部','尾部减中位数','配对 95% 区间','事后最优 32 头¹'],cost),
    '__D__':tab(['模型','长度','全矩阵头','映射 MiB','角表峰值 MiB','热更新 MAC','组点积 MAC','阶数中位','阶数最大'],detail),
    '__F__':tab(['长度','单信号 CCX','直接制备门','每份态 CCX 下限','经典向量操作','435 份 CCX 下限','等权操作数比'],comp),'__INPUT__':json.dumps({n:[f[n]['min_loader_ccx'],f[n]['classic_vector_ops']] for n in ns})}
    html=(D/'src/layout.html').read_text()
    for k,v in subs.items():html=html.replace(k,v)
    (D/'Phase11D.html').write_text(html)
if __name__=='__main__':write()
