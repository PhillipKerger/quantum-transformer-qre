"""Verify the official checkpoint and build text-anchored PG-19 windows."""
import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
MANIFEST = ROOT / "qwen_5090/scale/books.csv"
BUCKET = "https://storage.googleapis.com/deepmind-gutenberg"
LENGTHS = (256, 512, 1024, 2048, 4096, 8192, 16384)
COUNTS = {"validation": 2, "test": 32}
QWEN = "Qwen/Qwen3-4B-Base"
QWEN_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
QWEN_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
MODEL = "google/gemma-4-E4B"
REVISION = "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"

# Public Hugging Face revision metadata. SHA-256 for large files, Git
# blob IDs (including the Git header) for the smaller repository files.
FILES = {
    "config.json": "080fd8d51bb6e846df168157c9d57b928a2a2687",
    "generation_config.json": "a07eb97486e34532ffd3cf64e44cba33af40127c",
    "tokenizer_config.json": "54a4569882af13f7bf57fdf459f2db243ff29680",
    "tokenizer.json": "7b512484de7440c449024ae8686cb8dbab12f2cf59bb53aaa89760cd6d86320a",
    "model.safetensors": "43fb96cec3045b72852c787540300dc5b258634b7a025f7c80355ac0788b9651",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(path, expected):
    if len(expected) == 40:
        header = f"blob {path.stat().st_size}\0".encode()
        actual = hashlib.sha1(header + path.read_bytes(), usedforsecurity=False).hexdigest()
    else:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checkpoint mismatch for {path.name}")


def verify_model(model):
    for name, digest in FILES.items():
        verify(model / name, digest)


def fetch(model, assets, repo=MODEL, revision=REVISION):
    from huggingface_hub import hf_hub_download
    for name in assets:
        if not (model / name).exists():
            print("Fetching", repo, name, flush=True)
            hf_hub_download(repo, name, revision=revision, local_dir=model)


def manifest():
    with MANIFEST.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len({r["book_id"] for r in rows}) != sum(COUNTS.values()):
        raise ValueError("Check the Qwen PG-19 manifest")
    return rows


def book_text(row, books, download):
    book, split, generation = row["book_id"], row["split"], row["generation"]
    if split not in COUNTS or not book.isdigit() or not generation.isdigit():
        raise ValueError("Invalid PG-19 identifier")
    path = books / split / f"{book}.txt"
    if not path.exists() and download:
        with urlopen(f"{BUCKET}/{split}/{book}.txt?generation={generation}", timeout=90) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if sha(raw) != row["book_sha256"]:
        raise ValueError(f"Source changed in PG-19 book {book}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw.decode("utf8")


def qwen_anchor(row, encoded):
    end = int(row["endpoint"])
    ids = np.asarray(encoded.ids, dtype="<i4")
    if (len(ids) != int(row["tokens"]) or
            sha(ids[end-16384:end].tobytes()) != row["prefix_sha256"] or
            sha(ids[end-15:end+1].tobytes()) != row["targets_sha256"]):
        raise ValueError(f"Qwen tokenization mismatch in {row['book_id']}")
    return encoded.offsets[end-15][0], encoded.offsets[end][1]


def choose(offsets, anchor):
    """Pick the nearest safe wordpiece start, earlier on ties."""
    usable = [n for n in LENGTHS if n+1 <= len(offsets)]
    if not usable:
        raise ValueError("Too few tokens even at the shortest length")
    minimum = usable[-1]-15
    # Avoid splitting a character across context and targets when byte fallback
    # produces multiple tokens mapping to the same source character.
    eligible = (j for j in range(1, len(offsets)-15)
                if offsets[j-1][1] <= offsets[j][0] < offsets[j][1])
    natural = min(eligible, key=lambda j: (abs(offsets[j][0]-anchor), j))
    if natural >= minimum:
        return natural, natural
    forward = (j for j in range(minimum, len(offsets)-15)
               if offsets[j-1][1] <= offsets[j][0] < offsets[j][1])
    return next(forward, natural), natural


def build(cache, model, books, download=False):
    qdir = cache / "model"
    if download:
        fetch(qdir, ["tokenizer.json"], QWEN, QWEN_REVISION)
    verify(qdir / "tokenizer.json", QWEN_SHA)
    verify(model / "tokenizer.json", FILES["tokenizer.json"])
    qwen, gemma = (Tokenizer.from_file(str(d / "tokenizer.json")) for d in (qdir, model))
    special = {i for i, tok in gemma.get_added_tokens_decoder().items() if tok.special}
    entries = manifest()
    arrays, rows = {}, []
    for split, count in COUNTS.items():
        windows, names, lengths = [], [], []
        for row in (r for r in entries if r["split"] == split):
            book = row["book_id"]
            text = book_text(row, books, download)
            start, stop = qwen_anchor(row, qwen.encode(text, add_special_tokens=False))
            encoded = gemma.encode(text, add_special_tokens=False)
            offsets = encoded.offsets
            first, natural = choose(offsets, start)
            end = first+15
            usable = min(end, LENGTHS[-1])
            # Right alignment preserves all target IDs at every shorter length.
            window = np.full(LENGTHS[-1]+1, -1, dtype="<i4")
            tokens = encoded.ids[end-usable:end+1]
            if special.intersection(tokens):
                raise ValueError(f"Special token in window for book {book}")
            window[-len(tokens):] = tokens
            a, z = offsets[first][0], offsets[end][1]
            rows.append(dict(split=split, book_id=book, qwen_start=start, qwen_stop=stop,
                             gemma_start=a, gemma_stop=z, start_delta=a-start, stop_delta=z-stop,
                             qwen_endpoint=int(row["endpoint"]), gemma_endpoint=end,
                             gemma_tokens=len(offsets), nearest_endpoint=natural+15,
                             moved_for_length=int(natural != first), exact_start=int(start == a),
                             max_n=usable, prefix_sha256=sha(window[-usable-1:-1].tobytes()),
                             targets_sha256=sha(window[-16:].tobytes())))
            windows.append(window)
            names.append(book)
            lengths.append(usable)
        if len(windows) != count:
            raise ValueError(f"Incomplete split {split}")
        arrays[split] = np.stack(windows)
        arrays[split + "_ids"] = np.array(names)
        arrays[split + "_max_n"] = np.array(lengths)
        print(split, {n: sum(m >= n for m in lengths) for n in LENGTHS}, flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "gemma_anchors.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez(cache / "gemma_books.npz", revision=REVISION, **arrays)
    print("Exact starts", sum(r["exact_start"] for r in rows),
          "moved to fit length", sum(r["moved_for_length"] for r in rows), flush=True)


def get_books(cache, split, n):
    """Return only eligible windows. Last 16 IDs are teacher-forced labels."""
    if split not in COUNTS or n not in LENGTHS:
        raise ValueError("Unexpected split or length")
    with np.load(cache / "gemma_books.npz", allow_pickle=False) as f:
        if "revision" not in f or f["revision"].item() != REVISION:
            raise ValueError("Regenerate the PG-19 windows for this checkpoint revision")
        ids, keys, lengths = f[split], f[split+"_ids"], f[split+"_max_n"]
    with (cache / "gemma_anchors.csv").open(encoding="utf8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    expected = [r["book_id"] for r in manifest() if r["split"] == split]
    if list(keys) != expected or len(expected) != COUNTS[split]:
        raise ValueError("Different PG-19 sample")
    for row, key, seq, m in zip(rows, keys, ids, lengths, strict=True):
        if (row["book_id"] != key or int(row["max_n"]) != m or
                sha(seq[-m-1:-1].tobytes()) != row["prefix_sha256"] or
                sha(seq[-16:].tobytes()) != row["targets_sha256"]):
            raise ValueError(f"Invalid Gemma window in {key}")
    subset = lengths >= n
    out = ids[subset, -n-1:]
    if not len(out) or (out < 0).any():
        raise ValueError("No eligible windows or unexpected padding")
    return out, keys[subset]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--model", type=Path, help="Gemma checkpoint folder (default CACHE/gemma4)")
    p.add_argument("--books", type=Path, help="PG-19 root with test and validation folders")
    p.add_argument("--download", action="store_true", help="Fetch missing public and authorized files")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--model-only", action="store_true")
    group.add_argument("--books-only", action="store_true", help="Only the two tokenizers and PG-19")
    args = p.parse_args()
    model = args.model or args.cache / "gemma4"
    if args.download:
        fetch(model, ["tokenizer.json"] if args.books_only else FILES)
    if not args.books_only:
        verify_model(model)
        print("Verified", MODEL, REVISION, flush=True)
    if not args.model_only:
        books = args.books or args.cache / "pg19"
        if args.books is None and not books.exists():
            shared = ROOT.parent / "qwen-prefix-mean-5090/assets/pg19"
            if shared.is_dir():
                books = shared
        build(args.cache, model, books, args.download and books == args.cache / "pg19")
        for split in COUNTS:
            for n in LENGTHS:
                get_books(args.cache, split, n)
