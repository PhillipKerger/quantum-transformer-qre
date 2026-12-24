"""Lock paired prompt boundaries for both model families from the PG-19 manifest."""
import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from gemma_5090.inputs import (CACHE, FILES, QWEN_SHA, ROOT, book_text, manifest,
                               qwen_anchor, sha, verify)

LENGTHS = (1024, 4096)
SIZE = max(LENGTHS)
FAMILIES = ("qwen", "gemma")
N_PROMPTS = {"validation": 4, "test": 64}
HASHES = {
    "qwen_validation": "dace6a6cd3a66c8a519ecc08e48da90ad36d9afbbd35acc12928c25ae33f4c89",
    "gemma_validation": "7333263b423fc294a0bf7503465c7bb2254b73a0f43e9738b85360f909246c0f",
    "qwen_test": "18c0c5cc853cac71f53e825c292078b387c7d4267980f1b3fcd958fca77129c9",
    "gemma_test": "21aa25621782c1296d37ffe32ea72888e2e907259c91b02fd5f58fa193ddefca",
}


def read(cache, family, split):
    key = f"{family}_{split}"
    with np.load(cache / "rollout_prompts.npz", allow_pickle=False) as f:
        data = f[key]
    if (data.shape != (N_PROMPTS[split], SIZE) or data.dtype != "<i4"
            or sha(data.tobytes()) != HASHES[key]):
        raise ValueError(f"Prompt digest mismatch for {key}")
    return data


def safe(offsets, j):
    a, b = offsets[j]
    return offsets[j-1][1] <= a < b


def nearest(offsets, anchor):
    eligible = (j for j in range(SIZE, len(offsets)) if safe(offsets, j))
    return min(eligible, key=lambda j: (abs(offsets[j][0] - anchor), j))


def make(cache, books):
    paths = [cache / d / "tokenizer.json" for d in ("model", "gemma4")]
    verify(paths[0], QWEN_SHA)
    verify(paths[1], FILES["tokenizer.json"])
    toks = [Tokenizer.from_file(str(p)) for p in paths]
    special = [{i for i, t in tok.get_added_tokens_decoder().items() if t.special}
               for tok in toks]
    prompts = {f"{family}_{split}": [] for family in FAMILIES for split in N_PROMPTS}
    deltas = {split: [] for split in N_PROMPTS}
    for row in manifest():
        split = row["split"]
        text = book_text(row, books, False)
        q, g = (t.encode(text, add_special_tokens=False) for t in toks)
        qwen_anchor(row, q)
        qo, go = q.offsets, g.offsets
        qt, gt = q.ids, g.ids
        end = int(row["endpoint"]) - 15
        if not safe(qo, end):
            raise ValueError("Original target starts inside a character")
        earlier = end - 8192
        while earlier >= SIZE and not safe(qo, earlier):
            earlier -= 1
        if earlier < SIZE:
            raise ValueError("Short Qwen prompt")
        gs = []
        for start in (end, earlier):
            anchor = qo[start][0]
            j = nearest(go, anchor)
            gs.append(j)
            delta = go[j][0] - anchor
            deltas[split].append(delta)
            if abs(delta) > 16:
                raise ValueError("Anchors differ by more than 16 characters")
            for family, seq, forbidden in zip(FAMILIES, (qt[start-SIZE:start], gt[j-SIZE:j]),
                                               special, strict=True):
                if len(seq) != SIZE or forbidden.intersection(seq):
                    raise ValueError("Unexpected prompt length or special tokens")
                prompts[f"{family}_{split}"].append(seq)
        if gs[0] - gs[1] < SIZE:
            raise ValueError("Overlapping Gemma prompts")
    out = {}
    for split, ds in deltas.items():
        print(split, "boundary differences (characters)", min(ds), max(ds),
              "exact", ds.count(0), "/", len(ds))
        out[f"delta_{split}"] = np.asarray(ds, dtype="<i4")
        for family in FAMILIES:
            name = f"{family}_{split}"
            x = np.asarray(prompts[name], dtype="<i4")
            if x.shape != (N_PROMPTS[split], SIZE):
                raise ValueError("Incomplete PG-19 manifest")
            print(name, sha(x.tobytes()))
            if sha(x.tobytes()) != HASHES[name]:
                raise ValueError(f"Prompt digest mismatch for {name}")
            out[name] = x
    np.savez(cache / "rollout_prompts.npz", **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--books", type=Path)
    args = parser.parse_args()
    books = args.books or args.cache / "pg19"
    if args.books is None and not books.exists():
        books = ROOT.parent / "qwen-prefix-mean-5090/assets/pg19"
    make(args.cache, books)
