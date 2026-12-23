"""Replay the published article/cut pairs. Never resample a target for Qwen."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-4B-Base"
REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
NEWS_SHA = "04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e"
WEIGHTS = [
    "4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241",
    "f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826",
    "c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965",
]
FILES = {
    "config.json": "304b2545a258d35620f1d4bf46940c0471d9baa00715ff8e77f84c2fca5057c1",
    "generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
    "model.safetensors.index.json": "d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c",
    "tokenizer_config.json": "3c04ed3ca964ea2f6b2b5faf0dc4d31aec1cb1e8b4bcf63f402d295046b422b5",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {path}")


def download_model(cache):
    """Fetch the public files only, with no dataset or model code execution."""
    from huggingface_hub import hf_hub_download

    assets = dict(FILES)
    assets.update({f"model-{i:05}-of-00003.safetensors": h for i, h in enumerate(WEIGHTS, 1)})
    for filename, digest in assets.items():
        dest = cache / "model" / filename
        if not dest.exists():
            hf_hub_download(MODEL, filename, revision=REVISION, local_dir=dest.parent)
        verify(dest, digest)


def download(cache):
    from huggingface_hub import hf_hub_download

    download_model(cache)
    news = cache / "news.parquet"
    if not news.exists():
        path = hf_hub_download("abisee/cnn_dailymail", "3.0.0/test-00000-of-00001.parquet",
                               repo_type="dataset", local_dir=cache)
        verify(Path(path), NEWS_SHA)
        Path(path).rename(news)
    verify(news, NEWS_SHA)


def anchors():
    with np.load(ROOT / "Phase12/validation/smol.npz") as data:
        held = data["docs"]
    meta = json.loads((ROOT / "Phase11D/inputs/anchors11d.json").read_text())
    grid = np.array([[r["doc"], r["article_sha256"], r["char"]]
                     for r in meta if r["corpus"] == "news"])
    if (held.shape != (64, 3) or grid.shape != (128, 3)
            or len(set(held[:, 1]) | set(grid[:, 1])) != 128
            or not np.array_equal(grid[::2, :2], grid[1::2, :2])):
        raise ValueError("Unexpected anchors or article overlap")
    return {"validation": held, "sweep": grid}


def encode_target(tok, texts, doc, digest, cut):
    text, cut = texts[int(doc)].as_py(), int(cut)
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise ValueError(f"Article {doc} changed")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets, ids = enc["offset_mapping"], enc["input_ids"]
    starts = [i for i, (a, b) in enumerate(offsets) if a == cut and b > a]
    if len(starts) != 1:
        raise ValueError(f"Article {doc} has no unique token start at {cut}")
    j = starts[0]
    prefix = tok.encode(text[:cut], add_special_tokens=False)
    if prefix != ids[:j]:
        raise ValueError(f"Article {doc} has incompatible prefix at {cut}")
    return prefix, ids[j]


def prepare(cache):
    verify(cache / "news.parquet", NEWS_SHA)
    for filename, digest in FILES.items():
        verify(cache / "model" / filename, digest)
    texts = pq.read_table(cache / "news.parquet", columns=["article"])["article"]
    tok = AutoTokenizer.from_pretrained(cache / "model", local_files_only=True)
    cohorts = {}
    for name, docs in anchors().items():
        n = 256 if name == "validation" else 1024
        positions, inputs, targets = [], [], []
        for doc, digest, cut in docs:
            prefix, target = encode_target(tok, texts, doc, digest, cut)
            j = len(prefix)
            if j < min(n, 512):
                raise ValueError(f"Article {doc}, cut {cut}: incompatible prefix, {j} tokens for N={n}")
            positions.append(j)
            inputs.append(prefix[-n:])
            targets.append(target)
        positions = np.asarray(positions)
        print(name, len(docs), "targets, minimum prefix", positions.min(), flush=True)
        if name == "sweep":
            spacing = positions[1::2] - positions[::2]
            if spacing.min() < 64:
                raise ValueError("Target spacing below 64 tokens")
            print("Minimum spacing", spacing.min(), "short prefixes", int((positions < n).sum()))
        cohorts[name] = dict(docs=docs, positions=positions,
                             ids=inputs, targets=np.array(targets))
    return cohorts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "tmp")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--download", action="store_true")
    group.add_argument("--download-model", action="store_true",
                       help="Fetch and verify only the Qwen checkpoint and tokenizer")
    args = parser.parse_args()
    if args.download_model:
        download_model(args.cache)
    else:
        if args.download:
            download(args.cache)
        prepare(args.cache)
