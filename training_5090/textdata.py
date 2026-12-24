"""Reproduce the matched WikiText-103 byte-level BPE streams. No GPU required."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "tmp/training_text"
MANIFEST = HERE / "corpus.json"
DATASET = "Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
FOLDER = "wikitext-103-raw-v1"
FILES = {
    "train-00000-of-00002.parquet": "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
    "train-00001-of-00002.parquet": "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720",
    "validation-00000-of-00001.parquet": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test-00000-of-00001.parquet": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
EOS = "<|endoftext|>"
VOCAB = 8192
STRIDE = 19


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources(cache, download):
    for name, digest in FILES.items():
        path = cache / FOLDER / name
        if not path.exists() and download:
            from huggingface_hub import hf_hub_download
            hf_hub_download(DATASET, f"{FOLDER}/{name}", repo_type="dataset",
                            revision=REVISION, local_dir=cache)
        if sha(path) != digest:
            raise ValueError(f"Source checksum mismatch in {name}")


def batches(cache, split):
    blank = True
    skip = False
    excluded = 0
    for name in FILES:
        if name.startswith(split):
            source = pq.ParquetFile(cache / FOLDER / name)
            for batch in source.iter_batches(batch_size=1024, columns=["text"]):
                rows = []
                for line in batch.column(0).to_pylist():
                    heading = (blank and line.startswith(" = ") and
                               not line.startswith(" = = ") and line.endswith(" = \n"))
                    blank = not line
                    if heading:
                        # One shared title in the pinned train and held-out splits.
                        skip = split == "train" and line.strip() == "= The Hustler ( film ) ="
                        excluded += int(skip)
                    if line and not skip:
                        rows.append((line, heading))
                if rows:
                    yield rows
    if excluded != int(split == "train"):
        raise ValueError("Unexpected count of excluded training documents")


def train_tokenizer(cache):
    lines = (line for batch in batches(cache, "train") for line, _ in batch)
    sample = (line for i, line in enumerate(lines) if i % STRIDE == 0)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, show_progress=False,
                                  initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
                                  special_tokens=[EOS])
    tok.train_from_iterator(sample, trainer=trainer)
    if tok.token_to_id(EOS) != 0 or tok.get_vocab_size() != VOCAB:
        raise ValueError("Unexpected vocabulary")
    return tok


def encode(cache, split, tok):
    path = cache / f"{split}.bin.part"
    titles = set()
    bodies = set()
    body = None
    starts = []
    count = 0
    with path.open("wb") as f:
        for rows in batches(cache, split):
            lines = [line for line, _ in rows]
            ids = []
            for (line, heading), encoding in zip(rows, tok.encode_batch(lines), strict=True):
                if heading:
                    if count + len(ids):
                        ids.append(0)
                    if body is not None:
                        bodies.add(body.digest())
                    body = hashlib.sha256()
                    starts.append(count + len(ids))
                    titles.add(line)
                elif body is None:
                    raise ValueError("Expected a top-level article heading")
                else:
                    body.update(line.encode("utf8"))
                if EOS in line:
                    raise ValueError("Reserved token appeared in source")
                ids.extend(encoding.ids)
            count += len(ids)
            f.write(np.asarray(ids, dtype="<u2").tobytes())
        f.write(b"\0\0")
        count += 1
    if not starts or starts[0] != 0 or path.stat().st_size != count * 2:
        raise ValueError("Unexpected boundaries or stream size")
    bodies.add(body.digest())
    if count <= (100_663_296 if split == "train" else 262_144):
        raise ValueError(f"Stream too short: {split} {count}")
    report = dict(tokens=count, articles=len(starts), distinct_titles=len(titles), sha256=sha(path))
    if split != "train":
        report["starts"] = starts
    return report, titles, bodies


def verify(cache=CACHE, manifest=MANIFEST):
    info = json.loads(manifest.read_text())
    for name, data in info["splits"].items():
        if sha(cache / f"{name}.bin") != data["sha256"]:
            raise ValueError(f"Stream failed verification: {name}")
    if sha(cache / "tokenizer.json") != info["tokenizer_sha256"]:
        raise ValueError("Tokenizer failed verification")
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--download", action="store_true", help="Download missing public shards")
    p.add_argument("--verify", action="store_true", help="Check already tokenized streams")
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    args = p.parse_args()
    cache = args.cache
    if args.verify:
        verify(cache, args.manifest)
        print("Verified local tokenized streams and tokenizer")
        return
    start = perf_counter()
    sources(cache, args.download)
    print("Verified all input shards", round(perf_counter()-start, 1))
    tok = train_tokenizer(cache)
    tokenizer = cache / "tokenizer.json.part"
    tok.save(str(tokenizer))
    print("Trained tokenizer", sha(tokenizer), round(perf_counter()-start, 1))
    study = dict(dataset=DATASET, revision=REVISION, subset=FOLDER,
                 source_sha256=FILES, tokenizer_sha256=sha(tokenizer), vocab=VOCAB, eos=0,
                 tokenizer_sample_stride=STRIDE, splits={})
    titles = set()
    bodies = set()
    for split in ("val", "test", "train"):
        report, names, texts = encode(cache, split, tok)
        if names & titles:
            raise ValueError(f"Article headings repeated across splits: {len(names & titles)}")
        if bodies & texts:
            raise ValueError(f"Article bodies repeated across splits: {len(bodies & texts)}")
        titles.update(names)
        bodies.update(texts)
        study["splits"][split] = report
        print(split, report["tokens"], report["articles"], round(perf_counter()-start, 1))
    if args.manifest.exists():
        if json.loads(args.manifest.read_text()) != study:
            raise ValueError("Tokenization differs from the archived manifest")
    else:
        args.manifest.write_text(json.dumps(study, indent=2)+"\n")
    for file in ("tokenizer.json", "train.bin", "val.bin", "test.bin"):
        (cache / (file+".part")).replace(cache / file)
    verify(cache, args.manifest)
    print("Done", round(perf_counter()-start, 1))


if __name__ == "__main__":
    main()
