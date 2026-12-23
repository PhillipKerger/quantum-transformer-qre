"""Build a review archive without weights, token IDs or prompts."""
from pathlib import Path
import hashlib,zipfile
base=Path(__file__).resolve().parent
files=sorted([i for i in base.rglob('*') if i.is_file() and i.name!='SHA256SUMS' and i.suffix in {'.md','.py','.npz','.csv','.png','.pdf','.html','.tex'}])
manifest=base/'SHA256SUMS'
manifest.write_text(''.join(hashlib.sha256(i.read_bytes()).hexdigest()+'  '+str(i.relative_to(base))+'\n' for i in files))
with zipfile.ZipFile(base.parent.parent/'Phase12_Combined.zip','w',zipfile.ZIP_DEFLATED) as z:
 for i in files+[manifest]:z.write(i,i.relative_to(base.parent))
