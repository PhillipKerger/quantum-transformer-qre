# Language modeling data

We use [WikiText-103 raw v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1),
an English Wikipedia corpus. The model training experiment and the earlier
PG-19 inference study have different tokenizers and evaluation sets.
Compare losses within the matched training study.

| Prepared stream | Article boundaries | Distinct titles | Available BPE tokens |
|---|---:|---:|---:|
| Train | 28,476 | 28,234 | 134,769,318 |
| Validation | 60 | 60 | 281,241 |
| Test | 60 | 60 | 322,009 |

These counts describe the complete streams. A training run consumes only
its specified token budget. The [manifest](corpus.json) records the
revision, SHA-256 digests of the four original files, tokenizer and
token streams, and zero-based article offsets for validation and test.

## Corpus isolation

The raw files contain an article titled *The Hustler (film)* in both
train and test. We exclude the training occurrence before fitting the
tokenizer or preparing model inputs. We check for identical titles and
exact body matches across the three resulting splits. The body digest
covers concatenated UTF-8 lines after the top-level heading, including
any subheadings. Repetitions within training are retained. These checks
cannot rule out shared passages or near duplicates.

We read the two training shards in their numbered order. A title is a
single-equals heading immediately after an empty row or at the very
start. This rule distinguishes table entries and nested section headings.
We discard empty rows and keep the raw spacing and newline characters
in all other rows. The streams follow the source order.

## Tokenization

We fit one byte-level BPE vocabulary on every 19th nonempty line of the
filtered training split, starting with line zero. We use all 256 bytes
in the initial alphabet, no added prefix space and no text normalization.
There are 8,192 IDs in total, including the end-of-text marker with ID 0.
We tokenize each nonempty line separately and insert one end-of-text
marker after every article. The packed files are flat little-endian
unsigned 16-bit arrays. A fixed-length window can cross an article
boundary. The tokenizer, source text and streams stay in the ignored
`tmp/training_text/` directory.

## Reproduction

From the repository root with Python 3.12, NumPy, `tokenizers==0.21.4`,
`pyarrow==19.0.1` and `huggingface-hub==0.36.2` installed, run

```bash
python training_5090/textdata.py --download
python training_5090/textdata.py --verify
```

The first command fetches missing public files and rebuilds the streams
on CPU. It checks the original source hashes, exact cross-split matches
and the generated manifest before replacing local outputs. Omit
`--download` to use cached Parquet files. The second command checks the
existing tokenizer and three binary streams against the manifest.
