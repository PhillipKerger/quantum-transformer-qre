"""Fixed PG-19 windows re-tokenized with the matched language model's tokenizer."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tmp" / "sampling_5090"
SOURCE = ROOT / "qwen_5090" / "scale" / "books.csv"
TOKENIZER = ROOT / "tmp" / "training_text" / "tokenizer.json"
LENGTHS = (256, 1024, 4096, 16384, 32768, 65536, 131072)
MAX = LENGTHS[-1]


def digest(blob):
    return sha256(blob).hexdigest()


def collect(books):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    rows = []
    windows = {}
    with SOURCE.open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "test":
                continue
            book = row["book_id"]
            raw = (books / "test" / f"{book}.txt").read_bytes()
            if digest(raw) != row["book_sha256"]:
                raise ValueError(f"PG-19 book {book} checksum mismatch")
            encoded = tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False)
            ids = np.asarray(encoded.ids, dtype="<u2")
            stop = (len(ids) + MAX) // 2 if len(ids) >= MAX else 0
            if stop:
                windows[book] = ids[stop - MAX:stop].copy()
            rows.append(dict(book_id=book, generation=row["generation"],
                             book_sha256=row["book_sha256"], tokens=len(ids), end=stop,
                             window_sha256=digest(windows[book]) if stop else ""))
    rows.sort(key=lambda row: (-row["tokens"], int(row["book_id"])))
    for row in rows:
        row["selected"] = int(row["end"] > 0)
    return rows, windows


def corpus():
    tok_sha = json.loads((ROOT / "training_5090" / "corpus.json").read_text())["tokenizer_sha256"]
    if digest(TOKENIZER.read_bytes()) != tok_sha:
        raise ValueError("Use the tokenizer matching training_5090/corpus.json")
    signature = digest(SOURCE.read_bytes() + Path(__file__).read_bytes() + tok_sha.encode())
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"windows_{signature}.npz"
    if not path.exists():
        default = ROOT.parent / "qwen-prefix-mean-5090" / "assets" / "pg19"
        books = Path(os.environ.get("PG19_DIR", default))
        rows, windows = collect(books)
        temp = path.with_suffix(f".{os.getpid()}.npz")
        np.savez(temp, rows=json.dumps(rows), **windows)
        temp.replace(path)
    with np.load(path, allow_pickle=False) as cache:
        rows = json.loads(str(cache["rows"]))
        windows = {}
        for row in rows:
            if row["selected"]:
                ids = cache[row["book_id"]]
                if digest(ids) != row["window_sha256"] or ids.shape != (MAX,):
                    raise ValueError("Cached window mismatch")
                windows[row["book_id"]] = ids
    return rows, windows


if __name__ == "__main__":
    manifest, cohort = corpus()
    print("Eligible", {n: sum(r["tokens"] >= n for r in manifest) for n in LENGTHS})
    print("Selected", list(cohort))
