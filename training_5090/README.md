# What survives training from scratch?

**Taylor closely reproduces predictions of the Guo-normalized language
models even after training under that constraint.** On WikiText-103, the
swap changed 42 of 966,027 top-token choices across three checkpoints.
The Guo-trained models themselves had nearly twice the test perplexity
of the matched standard transformers.

The study uses the score scale from [Guo et al., theorem S9](https://arxiv.org/pdf/2402.16714v3#page=24)
with input and weight Frobenius norms, adapted per causal prefix and
head. It trains ordinary classical decoders. The **projected** control
uses the Q and K norms from the [earlier frozen Qwen study](../qwen_5090/scale/README.md).
Those two normalization rules behave differently on trained weights.

## Language modeling

We trained 12 decoders with 39,867,392 parameters each. Each run used
100,663,296 targets from [WikiText-103](data.md) at context length 256.
Within each seed all four models started from identical weights and
read identical batches. Final evaluation covers all 322,009 targets in
60 held-out articles. The table uses each model's own attention rule.

| Trained attention | Loss, nats per token | Perplexity | Next-token accuracy |
|---|---:|---:|---:|
| Standard | 3.27608 | 26.47 | 39.32% |
| Guo | 3.95175 | 52.03 | 29.46% |
| Running mean | 3.95124 | 52.00 | 29.48% |
| First-order Taylor | 3.95171 | 52.02 | 29.49% |

Guo's mean loss exceeded standard attention by **0.6757 nats/token**
(95% paired article interval 0.6473–0.7032). The three seed-specific
gaps were 0.6690, 0.6783 and 0.6797. The intervals hold the three
training seeds fixed. Mean, Taylor and Guo training finished very close
on this budget. That observation alone cannot tell us whether they
produce the same predictions.

![Loss trajectories and full inference swaps on WikiText](results/language.png)

### What happens if we change only attention at inference?

Here the weights always come from the **same Guo-trained checkpoint**.
TV is half the L1 distance between the complete next-token distributions
at each observed prefix. The baseline uses exact normalized softmax.

| Inference rule | Loss change, nats/token | Mean TV | Top-token agreement |
|---|---:|---:|---:|
| Taylor | −0.00000155 | 0.00003001 | 99.9957% |
| Running mean | +0.00010627 | 0.00112523 | 99.8057% |
| Projected | +0.00984 | 0.036592 | 93.8792% |
| Standard | +5.13629 | 0.874030 | 3.6498% |

Taylor changed 15, 16 and 11 greedy decisions on the same 322,009 targets
for seeds 1701, 1702 and 1703. Its mean TV was about 37 times smaller
than the running mean's. On the independent FP64 reference subset the
direct Taylor-to-Guo TV averaged 0.00002964, while FP32-to-FP64 TV for
each of these paths averaged below 0.00000084. Tiny signed loss changes
should not be interpreted as a substantive improvement.

The small swap errors describe **classical prediction fidelity** in
these models. They do not give a bound on arbitrary learned weights,
long free-running generations or coherent quantum states.

## Controlled retrieval and counting

A decoder sees 64 key–value pairs at length 256. Its last token asks
for the value of one randomly selected key. Each of 16 values occurs
exactly four times, so frequency alone cannot help. The count control
asks for a class determined by the proportion of marked tokens.

We trained 48 small decoders covering four tasks, four attention rules
and three seeds. Each used **10,485,760 input tokens**. Accuracy below
averages 2,048 fresh examples per seed at length 256 using each model's
training rule. The chance levels are 6.25% for recall and 12.5% for
counting.

| Input and initialization | Standard | Guo | Mean | Projected |
|---|---:|---:|---:|---:|
| Separate keys and values | 5.55% | 5.65% | 5.91% | 6.15% |
| Explicit pairs | 67.95% | 5.94% | 5.86% | 5.97% |
| Explicit pairs and initially aligned Q and K | 99.98% | 5.71% | 5.86% | 5.91% |
| Counting | 100% | 100% | 100% | 100% |

![Recall and counting accuracy across context lengths and training seeds](results/retrieval.png)

The original task was inconclusive because **standard attention also
failed**. The explicit-pair control supplies each record's key embedding
at its value position. It still requires selecting the right record.
Standard attention reached 6.35%, 97.56% and 99.95% across seeds.
This instability motivated a further control where Q and K weights
start equal and train independently. All attention variants received
the same change. The standard models then made one mistake in 6,144
trials, and the normalized models remained near chance. At 1,024 tokens,
outside the training lengths, standard accuracy in that control fell to
76.84%. The [task notes](tasks.md) give the exact input conventions.

These results isolate a **selective retrieval difficulty** under this
budget. Counting shows that the normalized models can learn an aggregate
statistic. The aligned control deliberately favors initial key matching
and was added after inspecting training behavior. Other initializations,
optimizers, budgets and encoding scales could change the outcome.
Neither task establishes an impossibility theorem.

## Time on the RTX 5090

The [pilot](results/pilot.json) projected about 48 minutes for the 12
language models. Their measured optimization time totaled **48 min 18 s**.
The main training command including the first 36 synthetic runs took
50 min 29 s. The supplementary 12 aligned runs took 38 s. Evaluation
of all 60 frozen checkpoints under all five rules took 2 min 54 s.
Together the training and evaluation commands took **54 min 1 s**,
excluding preparation, pilots and reporting. Peak PyTorch allocation
during training was 7.01 GiB.

## Reproduce

The [full protocol](methods.md) covers the score definitions, training,
held-out splits, paired comparisons and numerical checks. See the
[synthetic generator](tasks.md) and [language data manifest](data.md)
for sampling and provenance. Use Python 3.12 from the repository root.

Rebuild the summaries and figures from the numerical archives on CPU
with NumPy 2 and Matplotlib 3.11.2. The report tests also run without a GPU.

```bash
python training_5090/report.py
python training_5090/plot.py
python -m unittest training_5090.test_report -v
```

For new training use an isolated Linux or WSL2 environment. The commands
below keep the new results separate from the archived measurements.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r qwen_5090/requirements.txt matplotlib==3.11.2
python -m unittest discover -s training_5090 -v
python training_5090/textdata.py --download
python training_5090/engine.py --results tmp/training_replay
python training_5090/train.py --folder tmp/replay_models
python training_5090/evaluate.py --folder tmp/replay_models --results tmp/training_replay
python training_5090/report.py --results tmp/training_replay
python training_5090/plot.py --results tmp/training_replay
```

The training and evaluation commands accept `--tasks` to select
`recall`, `paired`, `aligned`, `count` or `lm`. The complete report
requires all five. Reusing a checkpoint directory skips completed runs.
Use unique directories if the code or data change. The pilot measures
throughput on synthetic inputs and random token IDs. Only the full
training jobs use the language corpus. The study publishes numerical
outcomes, settings and digests. The corpus, token IDs and model weights
remain local.

### Files for the manuscript

* [Synthetic results](results/retrieval.tex) and [language-model swaps](results/language.tex)
  are LaTeX fragments for `booktabs`.
* [Summary](results/summary.csv) gives means and seed ranges.
  [Individual metrics](results/metrics.csv) gives every seed, length and attention swap.
* [Paired contrasts](results/paired.csv) give differences and whole-article intervals.
  [Precision](results/precision.csv) compares evaluation with independent FP64 calculations.
* [Training runs](results/runs.csv), [learning curves](results/learning.csv),
  [attention diagnostics](results/diagnostics.csv) and the [raw arrays](results/raw/)
  support reanalysis without retraining.
