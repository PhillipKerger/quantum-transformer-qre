"""Document-disjoint paired targets; nested context lengths use identical target token."""
from __future__ import annotations
import re,random,hashlib


def parse_articles(lines):
    documents=[];parts=[];title=None
    for line in lines:
        s=line.strip()
        # Top-level WikiText article header, not '= = subsection = ='.
        if re.fullmatch(r'=\s+[^=].*?\s+=',s) and not re.search(r'=\s+=\s*$',s):
            if title is not None and parts:documents.append((title,'\n'.join(parts)))
            title=s.strip('= ').strip();parts=[]
        elif title is not None:parts.append(line)
    if title is not None and parts:documents.append((title,'\n'.join(parts)))
    return documents


def choose_anchors(tokenized_docs,max_n,documents,seed):
    if max_n<1 or documents<1:raise ValueError('invalid design')
    eligible=[(i,title,ids) for i,(title,ids) in enumerate(tokenized_docs) if len(ids)>max_n]
    if len(eligible)<documents:raise ValueError(f'Only {len(eligible)} documents have at least {max_n+1} tokens, requested {documents}')
    rng=random.Random(seed);out=[]
    for i,title,ids in rng.sample(eligible,documents):
        pos=rng.randrange(max_n,len(ids))
        out.append({'document_index':i,'title':title,'target_position':pos,'target':ids[pos], 'ids':ids[pos-max_n:pos]})
    return out,len(eligible)


def input_hash(ids):return hashlib.sha256(','.join(map(str,ids)).encode()).hexdigest()
