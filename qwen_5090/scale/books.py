"""Build the paired PG-19 windows from the frozen manifest or original listings."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import random
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "tmp"
SEED = 20261223
MAX_N = 16384
COUNTS = {"validation": 2, "test": 32}
TOKENIZER_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
BUCKET = "https://storage.googleapis.com/deepmind-gutenberg"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def candidates(split, sources, manifest):
    if sources is None:
        for row in manifest:
            if row["split"] == split:
                yield row["book_id"], row["generation"], row
    else:
        listing = json.loads((sources / f"{split}.json").read_text())
        order = sorted(listing, key=lambda r: r["name"])
        random.Random(f"{SEED}:{split}").shuffle(order)
        for item in order:
            yield Path(item["name"]).stem, item["generation"], item


def build(cache, books, sources=None, download=False):
    tokenizer_file = cache / "model/tokenizer.json"
    if sha(tokenizer_file.read_bytes()) != TOKENIZER_SHA:
        raise ValueError("Expected the pinned Qwen3-4B-Base tokenizer")
    tok = Tokenizer.from_file(str(tokenizer_file))
    manifest_path = HERE / "books.csv"
    if sources is None:
        with manifest_path.open(newline="", encoding="utf8") as f:
            manifest = list(csv.DictReader(f))
    else:
        manifest = []
    arrays, rows = {}, []
    for split, count in COUNTS.items():
        windows, names = [], []
        for book, generation, item in candidates(split, sources, manifest):
            if not book.isdigit() or not generation.isdigit():
                raise ValueError("Invalid PG-19 identifier")
            path = books / split / f"{book}.txt"
            if not path.exists() and download:
                with urlopen(f"{BUCKET}/{split}/{book}.txt?generation={generation}", timeout=90) as r:
                    raw = r.read()
            else:
                raw = path.read_bytes()
            if sources is not None:
                # Match the public GCS listing before pinning a stronger digest.
                expected = base64.b64decode(item["md5Hash"])
                if hashlib.md5(raw, usedforsecurity=False).digest() != expected:
                    raise ValueError(f"Source mismatch for {book}")
            elif sha(raw) != item["book_sha256"]:
                raise ValueError(f"Book changed for {book}")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            ids = tok.encode(raw.decode("utf8"), add_special_tokens=False).ids
            if len(ids) <= MAX_N:
                continue
            end = random.Random(f"{SEED}:{split}:{book}").randrange(MAX_N, len(ids))
            window = np.asarray(ids[end-MAX_N:end+1], dtype="<i4")
            if (window >= 151643).any():
                raise ValueError(f"Special token in window for {book}")
            rows.append(dict(split=split, book_id=book, generation=generation,
                             book_sha256=sha(raw), tokens=str(len(ids)), endpoint=str(end),
                             prefix_sha256=sha(window[:-1].tobytes()),
                             targets_sha256=sha(window[-16:].tobytes())))
            names.append(book)
            windows.append(window)
            if len(windows) == count:
                break
        if len(windows) != count:
            raise ValueError(f"Incomplete {split} split")
        arrays[split] = np.stack(windows)
        arrays[split + "_ids"] = np.array(names)
        print(split, arrays[split].shape, flush=True)
    if len({r["book_id"] for r in rows}) != len(rows) or len({r["book_sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated book in PG-19 cohort")
    if sources is None:
        if rows != manifest:
            raise ValueError("Tokenized data differ from the paired manifest")
    else:
        with manifest_path.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    np.savez(cache / "scale_books.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--books", type=Path, help="PG-19 root with validation/ and test/")
    parser.add_argument("--download", action="store_true", help="Fetch missing books from GCS")
    parser.add_argument("--reselect-from", type=Path, help="Rebuild books.csv using the two full GCS JSON listings")
    args = parser.parse_args()
    build(args.cache, args.books or args.cache / "pg19", args.reselect_from, args.download)
