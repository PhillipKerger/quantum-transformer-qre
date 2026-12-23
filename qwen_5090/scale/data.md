# Matched PG-19 contexts

[PG-19](https://github.com/google-deepmind/pg19) supplies the long passages.
The [manifest](books.csv) fixes 32 test books and two separate validation books
for pilots. Each book supplies one window, reused across settings and lengths.
Treat the book as the sampling unit. The 16 target tokens within a book are
consecutive observations, and the same targets recur at every length.

## Construct the local cache

After obtaining the pinned Qwen3-4B-Base tokenizer under `tmp/model/`, run
the following from the repository root.

```bash
python qwen_5090/scale/books.py --download
```

This fetches only missing files from the public `deepmind-gutenberg` bucket
at the object generations in the manifest. It verifies the raw book and
tokenizer SHA-256 hashes and writes `tmp/scale_books.npz`. To use an existing
copy, replace `--download` with `--books PATH` where PATH contains the
`test/` and `validation/` directories. Book text and token IDs stay local.

## Selection and alignment

For the original selection, we used the complete test and validation Google
Cloud Storage listings, each a JSON array of objects with `name`, `generation`
and `md5Hash`. We sorted each split lexicographically by object name and
shuffled with Python 3.12 `random.Random(f"20261223:{split}")`. We took the
first eligible books in that order, requiring at least 16,385 tokens. The
`--reselect-from PATH` option rebuilds the manifest from those full listings
named `test.json` and `validation.json`. Normal replay uses the checked-in
manifest directly.

We tokenized each complete UTF-8 book with no chat template or added special
tokens. With a fresh generator seeded by `f"20261223:{split}:{book_id}"`,
we sampled the zero-based endpoint `e` uniformly from 16,384 through the
last token index, inclusive. For a context length N, inputs are
`ids[e-N:e]` and the final 16 positions predict `ids[e-15:e+1]` with the
observed preceding tokens. Thus the last prediction sees N tokens and the
first scored prediction sees N−15. Hashes of the longest input and of
the 16 targets use little-endian signed 32-bit token IDs. All 34 windows
were checked independently against Transformers AutoTokenizer at each of
the seven lengths from 256 through 16,384.
