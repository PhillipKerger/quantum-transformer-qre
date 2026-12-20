from pathlib import Path
import pandas as pd,numpy as np
out=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(out/'worst_head.csv');b=pd.read_csv(out/'precision_check.csv')
r=a.groupby('model').agg(rows=('rows_observed','sum'),row_tv_violations=('rows_above_eps','sum'),max_row_tv=('max_native_row_tv','max'),max_center_shift_tv=('max_shift_tv','max'),max_log10_gap=('log10_formula_difference','max'))
r['row_precision_gate']=np.where(r.max_row_tv<.001,'PASS','FAIL')
r=r.join(b.groupby('model').mean(numeric_only=True).drop(columns=['doc']))
r['same_mean_decision']=((r.tv32<=.05)&(r.delta32<=.1))==((r.tv64<=.05)&(r.delta64<=.1))
r.to_csv(out/'precision_summary.csv')
print(r.to_string())
