# Final-token retrieval and counting

The [generator](synthetic.py) draws independent synthetic sequences at lengths
64, 128, 256, 512 and 1,024. A causal model classifies the label from the
last hidden state. Length includes the final query. All examples have the
same number of positions at any given length. No task needs padding.
The model receives token IDs only. The target is a separate class index.

| Training task | Generator argument | Input representation before position encoding | Output |
|---|---|---|---|
| `recall` | `"recall"` | Value embedding | Class 0–15 |
| `paired` | `"recall"` | Sum of key and value embeddings | Class 0–15 |
| `aligned` | `"recall"` | Same as paired, Q and K start equal | Class 0–15 |
| `count` | `"count"` | Binary tokens with delimiters | Class 0–7 |

The training task selects the input representation. The attention mode
is an independent choice. Only the two generator arguments above are
valid in `synthetic.batch`.

## Associative recall

For length N, draw M = N/4 distinct keys without replacement from IDs
0–255. Shuffle a multiset containing M/16 copies of each of 16 value IDs
256–271, independently of the keys. Position j in each list gives the pair
(key j, value j). Each record consists of four tokens in this order.

    OPEN   key   value   CLOSE

Choose one record uniformly at random. Replace the last CLOSE token of
the sequence with the chosen key. This final query can refer to any
record, including the last. The correct class is the associated value ID
minus 256. The answer is thus uniform over 16 classes even conditional on
the complete table before the query is drawn. The inventory of values
is identical in every example of the same length. Frequency alone
cannot reveal the association. Chance accuracy is **6.25%**.

Every value immediately follows its own key. A causal model can bind the
two at the value position and later use that representation to answer
the query. The number of distractors grows from 15 at N = 64 to 255 at
N = 1,024. Accuracy at longer lengths tests both longer sequences and
more associations. Restricting scores can change the training dynamics,
so an accuracy gap under one budget does not establish impossibility.

## Counting control

Choose a class c uniformly from 0 through 7. Among N/2 binary positions,
mark exactly the fraction (2c+1)/16 at randomly selected locations. Use
the unmarked token everywhere else in those positions. Alternate each
binary token with CLOSE, replacing the last CLOSE with a fixed COUNT
query. All supported lengths yield integral counts. Chance accuracy is
**12.5%**.

This is a count classification task with a length-independent mapping
from marked fraction to class. A uniform mean over token indicators
contains the required statistic. Success on this task helps distinguish
failure to retrieve the relevant pair from a general training failure.
It does not demonstrate arbitrary exact counting.

## Recall with explicit key–value binding

The `paired` control separates learning to bind adjacent tokens from
selecting a record. It reuses the complete `recall` sequences and labels
for a matched training seed. Before adding position information, the
[decoder](decoder.py) replaces each value embedding with the sum of that
embedding and its immediately preceding key embedding. This deterministic
operation adds no trainable parameters. The model still sees the original
key position and an unchanged final query.

Every record receives the same local transformation. The operation never
consults the query, labels or future tokens. There is no indicator for the
correct record. The answer is still the class of that record's value, with
chance accuracy **6.25%**. Using identical examples across the two training
conditions permits a paired comparison. Fresh evaluation draws use separate
random streams.

The supplementary `aligned` case keeps the pairing and starts the query
and key matrices equal, copying Q into K before the first update. The
matrices are independent parameters from that update onward. This gives
all four models an initial similarity signal and explicitly changes the
inductive bias. We added it after seeing unstable learning on the
three paired standard runs. The original runs remain in the results.

## Replay and checks

The generator uses a caller-supplied PyTorch random stream on the target
device. Reuse the same seed, device, sequence of shapes and software
environment for matched batches. Keep training and evaluation streams
separate. CPU and GPU streams need not produce identical examples.
The [tests](test_synthetic.py) independently decode the answers, check
the fixed value counts and key uniqueness, verify every supported length
and exercise random-state replay.

```bash
python -m unittest training_5090.test_synthetic -v
```
