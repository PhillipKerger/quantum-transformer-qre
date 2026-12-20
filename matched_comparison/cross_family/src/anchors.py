from assets import *
from experiment_data import parse_articles,input_hash
import pyarrow.parquet as pq
import re,random
def make():
    verify()
    tok={m:tokenizer(m) for m in MODELS}
    anchors=[];num=CFG['n_per_corpus'];n=CFG['context']
    for corpus,column in [('wiki','text'),('news','article')]:
        lines=pq.read_table(AS/(corpus+'.parquet'),columns=[column])[column].to_pylist()
        docs=[x[1] for x in parse_articles(lines)] if corpus=='wiki' else lines
        rng=random.Random(CFG['seed']+(corpus=='news'))
        order=list(range(len(docs)));rng.shuffle(order);kept=0
        for doc in order:
            text=docs[doc]
            if len(text)<900:continue
            enc={m:t(text,return_offsets_mapping=True,verbose=False,add_special_tokens=False) for m,t in tok.items()}
            candidates={m:{a:j for j,(a,b) in enumerate(z['offset_mapping']) if j>=n and b>a and text[a:a+1]==' ' and text[a+1:a+2].isascii() and text[a+1:a+2].isalpha()} for m,z in enc.items()}
            shared=sorted(set.intersection(*(set(d) for d in candidates.values())))
            if not shared:continue
            a=rng.choice(shared);by={}
            for m,z in enc.items():
                j=candidates[m][a];pre=z['input_ids'][j-n:j]
                assert z['offset_mapping'][j-1][1]<=a and tok[m].encode(text[:a],add_special_tokens=False,verbose=False)[-n:]==pre
                by[m]=dict(position=j,ids=pre,target=z['input_ids'][j],prefix_sha256=input_hash(pre))
            anchors.append(dict(corpus=corpus,doc=doc,char=a,article_sha256=hashlib.sha256(text.encode()).hexdigest(),models=by))
            kept+=1
            if kept==num:break
        assert kept==num
        print(corpus,'parsed',len(docs),'retained',kept,flush=True)
    assert len({a['article_sha256'] for a in anchors})==2*num
    # Keep the token IDs out of the published metadata.
    meta=[{**a,'models':{m:{k:v for k,v in d.items() if k!='ids'} for m,d in a['models'].items()}} for a in anchors]
    if (OUT/'anchors.json').exists():assert json.loads((OUT/'anchors.json').read_text())==meta
    else:save('anchors.json',meta)
    (AS/'inputs.json').write_text(json.dumps(anchors))
if __name__=='__main__':make()
