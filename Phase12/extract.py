from pathlib import Path
import numpy as np,shutil
d=Path('Phase12/inputs');d.mkdir(exist_ok=True)
shutil.copyfile('Phase11D/results/floors.csv',d/'floors.csv')
for m in ['pythia','opt','smol']:
 for n in [256,512,1024]:
  f=f'{m}_{n}.npz'
  a=np.load('Phase11D/inputs/'+f)
  np.savez_compressed(d/f,cc=a['test_cc'][...,0],gap=a['test_gap'])
