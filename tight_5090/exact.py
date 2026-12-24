"""CPU FP64 stress test. One full window per eligible WikiText test article."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from study import HERE, TMP, SEEDS
from checks import reference
from decoder import Decoder
from norms import scales
from train import digest
from evaluate import lm_windows


class Attention:
    def __init__(self, code, rule, executor):
        self.code, self.rule, self.executor = code, rule, executor

    def __call__(self, x, w, q, k, v, count):
        if self.rule == "estimate":
            a,b = scales(x,w,q.size(1),self.code)
        else:
            pairs = list(self.executor.map(lambda u:reference(u[None],w,q.size(1),self.code), x))
            a = torch.from_numpy(np.stack([p[0] for p in pairs]))
            b = torch.from_numpy(pairs[0][1])
        z = (q @ k.transpose(-1,-2))/(a[:,None,:,None]*b[None,:,None,None])
        if z.tril().norm(dim=-1).max() > 1+1e-7:
            raise ValueError("Score row norm outside contract")
        if self.rule == "taylor":
            weights = (1+z).tril()
            prob = weights/weights.sum(-1,keepdim=True)
        else:
            upper = torch.ones_like(z,dtype=torch.bool).triu(1)
            prob = z.masked_fill(upper,-torch.inf).softmax(-1)
        return prob @ v


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TMP/"tight_models")
    p.add_argument("--cache", type=Path, default=TMP/"training_text")
    p.add_argument("--results", type=Path, default=HERE/"results")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    start = perf_counter()
    # Keep BLAS at one thread for each NumPy job. Torch uses the CPU between layers.
    torch.set_num_threads(args.workers)
    x,y,_,doc,size = lm_windows(args.cache,device="cpu")
    full = np.where(size==256)[0]
    books, selected = np.unique(doc[full],return_index=True)
    selected = full[selected]
    print("Articles",len(books),"tokens",len(books)*256,flush=True)
    path = args.results/"direct.csv"
    with ThreadPoolExecutor(args.workers) as pool, path.with_suffix(".part").open("w",newline="") as f:
        writer = None
        for mode in ("SS","SF"):
            for seed in SEEDS:
                key = f"lm_{mode}_{seed}"
                model = Decoder("lm")
                model.load_state_dict(torch.load(args.folder/f"{key}.pt",map_location="cpu",weights_only=True))
                if digest(model)!=json.loads((args.folder/f"{key}.json").read_text())["final_sha256"]:
                    raise ValueError("Weight mismatch")
                model.requires_grad_(False).eval().double()
                for i in range(0,len(selected),args.workers):
                    sl = selected[i:i+args.workers]
                    ids = x[sl]
                    for rule in ("exact","estimate","taylor"):
                        out = model(ids,Attention(mode,rule,pool))
                        loss = -out.log_softmax(-1).gather(-1,y[sl].unsqueeze(-1)).mean((1,2))
                        scores = out.softmax(-1)
                        top = out.argmax(-1)
                        del out
                        if rule=="exact":
                            base,greedy= scores,top
                        tv = (scores-base).abs().sum(-1)/2
                        for j,ix in enumerate(sl):
                            row = dict(trained=mode,seed=seed,article=int(doc[ix]),rule=rule,
                                       targets=256,nll=float(loss[j]),tv=float(tv[j].mean()),
                                       max_tv=float(tv[j].max()),flips=int((greedy[j]!=top[j]).sum()))
                            if not np.isfinite(list(row.values())[5:]).all():
                                raise ArithmeticError("Invalid observation")
                            if writer is None:
                                writer = csv.DictWriter(f,fieldnames=row,lineterminator="\n")
                                writer.writeheader()
                            writer.writerow(row)
                        del scores
                    del base
                    f.flush()
                    print(key, min(i+args.workers,len(selected)), round(perf_counter()-start,1),flush=True)
    path.with_suffix(".part").replace(path)


if __name__ == "__main__":
    main()
