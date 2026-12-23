from pathlib import Path
from html import escape
import csv,base64,re
d=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((d/'results'/(name+'.csv')).open()))
a=read('model_summary');b=read('precision');c=read('structured')
def total(data,k):return sum(int(r[k]) for r in data)
def count(k):return sum(round(int(r['rows'])*float(r[k])) for r in a)
def image(name):
 return '<img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode((d/'results'/(name+'.png')).read_bytes()).decode()+'">'
def table(headers,rows):
 return '<div><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def fmt(x):return f'{float(x):.5g}'
def note(file):
 s=''
 for line in (d/file).read_text().splitlines():
  if not line.strip():continue
  t='h3' if line.startswith('#') else 'p'
  l=escape(line.lstrip('# ')).replace('**','').replace(chr(96),'')
  l=re.sub(r'https://arxiv.org/[a-zA-Z0-9./-]+',lambda m:'<a href="'+m[0]+'">'+m[0]+'</a>',l)
  s+=f'<{t}>{l}</{t}>'
 return s
front=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Phase 12 | Quantum attention</title>
<style>body{{max-width:970px;margin:4% auto;padding:0 5%;font:17px/1.55 system-ui;color:#213246}}h1,h2,h3{{color:#082f52;line-height:1.16}}h1{{font-size:clamp(31px,4vw,47px);max-width:850px;margin:18px 0}}h2{{margin:2em 0 .7em;border-top:2px solid #147771;padding-top:16px}}h3{{margin:1.5em 0 .6em}}aside{{font-size:20px;color:#05645f}}img,table{{width:100%}}div{{overflow:auto}}table{{font:14px/1.4 system-ui;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:10px 8px;border-bottom:1px solid #cfdce2}}th{{background:#113859;color:white}}tr:nth-child(even){{background:#f2f7f8}}td:first-child,th:first-child{{text-align:left}}small,summary,a{{color:#12616c}}summary{{font-size:19px;cursor:pointer;font-weight:650}}details{{margin:24px 0}}p{{overflow-wrap:anywhere}}@media print{{body{{font-size:10pt}}img,tr{{break-inside:avoid}}h2,h3{{break-after:avoid}}table{{font-size:8pt}}th{{color:#123}}}}</style>
<small>UC BERKELEY  /  QUANTUM TRANSFORMER RESEARCH  /  PHASE 12</small>
<h1>When does an attention query advantage survive data access?</h1>
<aside>With ideal row access, the score range controls the worst-case query gap. With a stored cache, the cost of providing that access can consume the savings.</aside>
<p>For the paper, distinguish three claims. The proof concerns all admissible inputs in a specified oracle model. The circuit bound applies to one fixed implementation. The replay describes {total(a,'rows'):,} attention rows on 64 previously studied articles. Each claim has a different unit of analysis.</p>
<h2>12A &nbsp; How many records must an algorithm read?</h2>
<p>For fixed classical vector error 1/8, success probability at least 2/3, unit-bounded values and a known score interval of width R, put M = min(N, exp R). A randomized classical method needs Θ(M) queries in the worst case. A quantum method with reversible access needs Θ(√M). The proof combines rejection sampling, amplification and a hidden-subset decision problem. The appendix gives the constants and precision assumptions.</p>
{table(['Score interval','Classical queries','Quantum queries'],[['Fixed width','Θ(1)','Θ(1)'],['R = ½ ln N','Θ(√N)','Θ(N¹ᐟ⁴)'],['R ≥ ln N','Θ(N)','Θ(√N)']])}
<p>At the same range ln N, one unusually high score yields a largest probability near ½. One unusually low score gives a largest probability near 1/N. Worst-case query complexity alone cannot predict the cost of an individual head.</p>
<h2>12B &nbsp; What can a coherent lookup cost?</h2>
<p>Charge each side for construction divided by reuse, updates, queries and output. At N = 1,024 and M = N, the illustrative unit-constant calculation allows a coherent call to cost up to 32 classical calls before setup costs. With a one-time build of N and two further units per step, 16 uses reduce the break-even price to 29.94. The proof supplies a separate conservative finite bound.</p>
{image('boundary')}
<p>In the fixed 11D implementation with no extra charges, 435 state preparations and an exact classical vector baseline, a Toffoli price of at least 0.000835 times the average scalar price rules out strict work savings at all three lengths. This is a sufficient condition. Reusing a coherent state or fusing operations changes the accounting. The study makes no hardware timing claim.</p>
<h2>12C &nbsp; Can structure change the comparison?</h2>
<p>Across 12 synthetic cases with 2 to 64 repeated key classes, exact aggregation and full-class Nyström reconstruction yielded maximum vector errors of {max(float(x['group_l2']) for x in c):.2g} and {max(float(x['nystrom_full_l2']) for x in c):.2g}. Removing the queried class from the landmarks raised the error above 1/8 in {sum(float(x['nystrom_miss_l2'])>.125 for x in c)} cases. The deterministic example isolates how landmark coverage matters.</p>
<p>After reading every row once, a classical cache can maintain a count and value sum for each class. A subsequent query scores only the distinct classes. The direct baseline benefits from this structure too. Coherent downstream processing would require a separate construction for the next layer. Guo et al. describe intermediate readout and reloading in Appendix C.7.</p>
<h2>12D &nbsp; What do the pretrained heads show?</h2>
<p>For each checkpoint we replayed 128 final positions at each of three lengths. The table summarizes all heads and layers. For uniform rejection sampling, the best constant envelope needs Npₘₐₓ trials on average per success. Computing this exact maximum by scanning is itself costly. The cache can instead maintain a centered radius and use a norm bound U. Under this bound, G = N exp(U)/Z is the expected trial count.</p>
{table(['Model','N','Rows','Median R','Median Npₘₐₓ','Median log₁₀ G','G > N','√G > N','Score TV > .001'],[[r['model'],r['N'],f"{int(r['rows']):,}",*[f"{float(r[k]):.2f}" for k in ['R50','median_Npmax','median_log10_G']],f"{100*float(r['frac_G_gt_N']):.1f}%",f"{100*float(r['frac_sqrtG_gt_N']):.1f}%",r['gap_fail']] for r in a])}
<p>Across all nine combinations, G exceeded N in {count("frac_G_gt_N"):,} of {total(a,"rows"):,} rows ({count("frac_G_gt_N")/total(a,"rows"):.2%}). The square-root scale √G exceeded N in {count("frac_sqrtG_gt_N"):,} rows ({count("frac_sqrtG_gt_N")/total(a,"rows"):.2%}). These percentages weight each row equally.</p>
<p>G above N means that even one accepted draw costs more expected proposals than a full scan has positions. Even the square-root query scale can exceed N for this particular envelope. It is a diagnostic for amplification, with algorithm-dependent constants. This comparison counts proposals only. It motivates tighter envelopes or an exact scan, and cannot exclude other samplers. Each plotted head uses the original base loader cost from Phase 11D.</p>
{image('heads')}
<h3>Precision changes inside the model and at the output</h3>
<p>Recomputing scores on fixed FP32 inputs reproduces {total(a,'gap_fail'):,} rows above TV 0.001. Running Pythia’s entire cached forward pass in double precision changes the inputs to later layers. In this second comparison, {total(b,'over_001'):,} of {total(b,'rows'):,} rows exceeded the same tolerance, with {total(b,'flips')} greedy prediction changes in 384 paired predictions.</p>
{table(['N','Rows over .001','Max row TV','Mean predictive TV','Max predictive TV','Top-1 changes','Mean ΔNLL (nat)'],[[r['n'],r['over_001'],fmt(r['max_row']),fmt(r['mean_prediction_TV']),fmt(r['max_prediction_TV']),r['flips'],fmt(r['delta_NLL'])] for r in b])}
<p>The comparisons share articles and target positions. They measure numerical sensitivity on a reused cohort. Extending the result to new documents, other checkpoints or noisy intermediate layers requires separate evidence.</p>
<details open><summary>Proof, assumptions and literature</summary>{note('Theory.md')}</details>
<details><summary>Reproduction notes and data definitions</summary>{note('README.md')}</details></html>'''
(d/'Phase12_Report.html').write_text(front)
