# Pairing Gemma 4 E4B with Qwen on PG-19

The replication starts from the [same manifest](../qwen_5090/scale/books.csv)
of 32 PG-19 test books and two separate validation books. We reuse the
published Qwen textual prediction locations. Each model predicts its own
tokens, so a pair identifies a book and nearby passage. Token boundaries,
the number of characters in 16 targets and the total amount of context
in characters can differ. Compare loss changes relative to each model's
own native baseline. Cross-tokenizer raw per-token perplexities are on
different scales.

## Prepare the cache

The replication uses the [official pretrained Gemma 4 E4B
checkpoint](https://huggingface.co/google/gemma-4-E4B) for text-only
inference. From the repository root, after installing the Python
dependencies, run

```bash
python gemma_5090/inputs.py --download
```

This fetches missing Gemma model files into `tmp/gemma4`, the pinned Qwen
tokenizer into `tmp/model` and missing public PG-19 texts into `tmp/pg19`.
It also recognizes the adjacent `qwen-prefix-mean-5090/assets/pg19` cache
when present. Use `--books PATH` for an existing PG-19 root containing
`test` and `validation` folders. Use `--model PATH` for an authorized local
Gemma snapshot. Omit `--download` for entirely local preparation.
`--books-only` needs the two tokenizers and texts. `--model-only` checks
the model without building the windows.

The [input script](inputs.py) pins
[Gemma revision 11b8250](https://huggingface.co/google/gemma-4-E4B/tree/11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd)
by SHA-256 for the large files and by Git blob ID for small configuration
files. It pins the [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539)
by SHA-256. The raw UTF-8 book bytes must match the original PG-19
generation and hash in the Qwen manifest.

## Define the 16 targets

1. Tokenize the entire book without chat formatting or special tokens.
   Recompute the Qwen input and target hashes. For original endpoint e,
   the reference character offset is the start of token e−15, which
   was the first of the 16 scored targets.
2. With the Gemma tokenizer, find the closest token start that leaves
   at least one previous token and 16 targets. Resolve ties in favor
   of the earlier token. Avoid splitting overlapping character offsets,
   including cases involving multiple tokens for a Unicode character.
3. If necessary, move this start forward just enough for the longest
   requested context that the complete book can support. This choice
   is fixed across all seven lengths. A book with fewer than 16,385
   Gemma tokens remains eligible at shorter lengths. Record movement
   explicitly so that an analysis can restrict to unshifted starts.
4. With Gemma endpoint g equal to that first token index plus 15,
   inputs at length N are `ids[g-N:g]`. The 16 targets are
   `ids[g-15:g+1]`. Causal teacher forcing allows the first target
   N−15 preceding tokens and the last target N preceding tokens.
   No prediction can see the token it is asked to predict.

`tmp/gemma_anchors.csv` records book IDs, 0-based character ranges
(exclusive stop), signed Gemma-minus-Qwen differences, token endpoints,
length eligibility and input/target hashes. `exact_start` indicates the
same first character in both tokenizations. `moved_for_length` indicates
a shift beyond the nearest eligible linguistic boundary.
`max_n` is the available Gemma prefix length capped at 16,384.
Hashes use little-endian signed 32-bit token IDs, excluding any padding.

With `tokenizers==0.22.2`, all 32 test and both validation books support
every length without moving the target start for length. The first target
starts at the same character in 31 test books and both validation books.
In book 43536 it starts one character later. Across the test set, the
Gemma 16-token end offset differs from Qwen's by −25 to +14 characters
(median absolute difference 5). Only two test books have both boundaries
in common. This pairing supports comparisons of changes within each model.

`tmp/gemma_books.npz` stores the right-aligned inputs and labels locally.
The loader `get_books(cache, split, n)` validates the revision, hashes and manifest order,
subsets eligible books, and returns only the final N+1 token IDs per book
and corresponding book IDs. No padding reaches the model. Do not distribute
the cache, source text or weights with the numerical outputs.

## Interpret the two attention groups

The Gemma 4 E4B text layers use eight query heads each. The 35 local layers
have width 256 per head and a 512-token sliding window. The seven global
layers use width 512 per head and the full prefix. At input length N,
the final query sees min(N, 512) keys locally and N keys globally.
Both groups use a native score multiplier of one. Width and visible key
count enter the loader estimates separately in `resources.csv`.
The per-book cost sums cover the layers in the corresponding group.
In `diagnostics.csv` each group has its own normalized Taylor bound.
The `local_` columns of `quality.csv` follow the original Qwen convention
for fixed-input diagnostics pooled across all layers.
