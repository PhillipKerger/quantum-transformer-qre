from pathlib import Path
import hashlib,json
d=Path(__file__).resolve().parents[1]
items=json.loads((d/'manifest.json').read_text())
for name,h in items.items():
    if hashlib.sha256((d/name).read_bytes()).hexdigest()!=h:raise ValueError(name)
print('Verified',len(items),'files')
