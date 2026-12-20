"""Check relative links, figures, earlier results and local delivery hashes."""
from common import *
import re
def included():
    for p in sorted(ROOT.rglob('*')):
        rel=p.relative_to(ROOT)
        if not p.is_file() or set(rel.parts)&{'assets','.cache','__pycache__'} or rel.as_posix()=='manifest.json':continue
        yield p
def verify():
    assets=json.loads((ROOT/'cross_family/results/assets.json').read_text())
    for v in assets:
        p=ROOT/'cross_family/assets'/v['path']
        if p.exists():
            with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==v['sha256']
    links=0
    for f in included():
        assert f.stat().st_size>0,f
        if f.suffix=='.md':
            for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
                if '://' not in link:
                    assert (f.parent/link).is_file(),(f,link)
                    links+=1
        if f.suffix=='.png':assert f.read_bytes().startswith(b'\x89PNG')
        if f.suffix=='.pdf':
            b=f.read_bytes();assert b.startswith(b'%PDF') and b'%%EOF' in b[-150:]
    record={'scope':'Phase 11A–11B and cross-family study. Input bundles are pinned separately.','files':[
         {'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in included()]}
    mf=ROOT/'manifest.json'
    if '--record' in sys.argv:
        with mf.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    assert json.loads(mf.read_text())==record
    print(len(record['files']),'snapshot files;',links,'local links verified')
if __name__=='__main__':verify()
