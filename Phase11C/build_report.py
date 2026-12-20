"""Render the study as a standalone Chinese report with local, interactive cost tables."""
from pathlib import Path
import json,csv
from html import escape
H=Path(__file__).resolve().parent
D=H/'results'
def read(n):
    with (D/(n+'.csv')).open() as f:return list(csv.DictReader(f))
names={'pythia':'Pythia-160M','opt':'OPT-125M','smol':'SmolLM2-135M'}
def table(cols,rows):
    def cells(r,t):return '<tr>'+''.join(f'<{t}>{v}</{t}>' for v in r)+'</tr>'
    return '<div class="scroll"><table><thead>'+cells(cols,'th')+'</thead><tbody>'+''.join(cells(r,'td') for r in rows)+'</tbody></table></div>'
def fmt(a,n=2):return f'{float(a):,.{n}f}'
def pair(a,k):return f"{fmt(a[k],4)} <small>[{fmt(a[k+'_lo'],4)}, {fmt(a[k+'_hi'],4)}]</small>"
def diagplot():
    svg=['<svg viewBox="0 0 820 270" role="img" aria-label="预测 TV 均值与文档自助法 95% 区间">']
    sx=lambda v:215+float(v)/.07*512
    svg.append(f'<rect x="215" y="14" width="{sx(.05)-215}" height="218" fill="#edf8f4"/>')
    for j in range(8):
        x=sx(.01*j);c='#117a66' if j==5 else '#dbe4e8'
        svg.append(f'<path d="M{x} 14V232" stroke="{c}" stroke-dasharray="4 3"/><text x="{x}" y="254" fill="#556b7b" text-anchor="middle">{j/100:.2f}</text>')
    for j,a in enumerate(read('quality_summary')):
        y=33+j*35+(j//2)*4
        lab=names[a['model']] if j%2==0 else ''
        t=a['policy'].replace('top','Top-').replace('t0.','t = 0.')
        color='#ad472b' if float(a['tv'])>.05 else '#14569a' if j%2 else '#077664'
        x,lo,hi=[sx(a[key]) for key in ('tv','tv_lo','tv_hi')]
        svg.append(f'<text x="3" y="{y+5}" fill="#112d44" font-weight="600">{lab}</text><text x="190" y="{y+5}" text-anchor="end">{t}</text><path d="M{lo} {y}H{hi}M{lo} {y-5}v10M{hi} {y-5}v10" stroke="{color}" stroke-width="2"/><circle cx="{x}" cy="{y}" r="5" fill="{color}"/><text x="807" text-anchor="end" y="{y+5}" font-weight="600" fill="{color}">{fmt(a["tv"],4)}</text>')
    return ''.join(svg)+'</svg>'
quality=table(['模型','方案','ΔNLL，nat [95%]','预测 TV [95%]','均值','两项上限'],[
 [names[z['model']],z['policy'].replace('top','Top-').replace('t0.','t = 0.'),pair(z,'delta'),pair(z,'tv'),*['通过' if z[k]=='True' else '超限' for k in ['passes_means','passes_marginal_limits']]] for z in read('quality_summary')])
cost=read('cost_summary')
counts=table(['模型','原始','仅改重点头','全对角','全矩阵','逐头选','改善篇数'],[
 [names[z['model']],*[fmt(z[k]) for k in ('base_total','focus_only_total','diag_total','balanced_total','selected_total')],z['improved_docs']+'/64'] for z in cost])
bounds=table(['重点头（从 0 编号）','原始 B','对角 B','矩阵 B','|分数| 峰值','充分阶数变化'],[
 [names[z['model']]+' · '+h,*[fmt(z[k]) for k in ['base_B','diag_B','balanced_B','max_abs_score']],fmt(z['base_degree'],0)+' → '+fmt(z['balanced_degree'],0)] for z,h in zip(cost,['L11/H8','L4/H6','L18/H8'])])
nat=table(['模型 · t=1','原始','逐头选择','再直制 4 头','再直制 32 头'],[[names[z['model']],*[fmt(z[k]) for k in ['base_total','selected_total','direct_4','direct_32']]] for z in read('native_summary')])
doc=(H/'template.html').read_text()
for k,v in [('QUALITY',quality),('PLOT',diagplot()),('BOUND',bounds),('COST',counts),('NATIVE',nat),('DATA',json.dumps(read('hybrid_summary'),ensure_ascii=False))]:
    doc=doc.replace('@@'+k+'@@',v)
assert '@@' not in doc
(H/'Phase11C.html').write_text(doc)
