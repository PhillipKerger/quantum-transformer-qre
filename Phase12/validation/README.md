# Phase 12 addendum | Independent article check at 256 tokens

Close the empirical phase at the tested scope. Keep the bounded-score theorem as supporting theory. Its search and amplification ingredients are established, and priority for this formulation remains unverified. Song et al. (https://arxiv.org/abs/2602.00874) explicitly allow preprocessing and exploit kernel structure. The no-advice query theorem does not rule out their construction. Focus the paper on the cost of providing access under matched output requirements. Defer a new coherent architecture to separate work.

## Predictive quality

Each cell below reports the mean with marginal 95% document bootstrap limits. A pass requires both upper limits below or equal to the original thresholds. The limits do not guarantee simultaneous coverage.

| Model | ΔNLL in nats (limit 0.10) | Predictive TV (limit 0.05) | Greedy agreement |
|---|---|---|---|
| Pythia-160M | 0.00002 [−0.01328, 0.01334] | 0.02620 [0.02304, 0.02953] | 96.88% |
| OPT-125M | 0.00955 [−0.00435, 0.02346] | 0.03394 [0.02905, 0.03970] | 91.41% |
| SmolLM2-135M | 0.00220 [−0.01415, 0.01896] | 0.03000 [0.02635, 0.03380] | 95.31% |

All three pass at 435 independent draws per head in a simulated final-position intervention across layers. The baseline is native cached decoding. These are fresh articles relative to the three anchor sets, from the same corpus. No claim about training overlap, longer contexts, generation, minimal draw counts or coherent hardware follows.

## Access sensitivity

For each block, select the largest key coordinate when the associated query coordinate is nonnegative and the smallest otherwise. The dot product upper-bounds every score in that block by termwise comparison. Take the largest block bound and cap it by the original centered norm bound. With fixed centering this requires 32 stored summary vectors per key head, linear construction, coordinate updates and 16 extra dot products per query head plus comparisons. Resetting the center can require a rebuild. These costs are additional to the counts below.

Of 35,712 native attention rows, the count with expected uniform rejection proposals G above 256 fell from 35,423 to 35,290. The count with √G above 256 fell from 34,204 to 30,689. The latter is an amplification scale, not a circuit count. The bounds were checked against native exact maxima in double arithmetic. Only 133 rows crossed the first threshold. The comparison motivates keeping the direct scan baseline. It cannot exclude better proposals or other algorithms.

## Reproduction

Place validation inside Phase12 in the original repository. Run QC_NO_RPC=1 pretrained_evaluation/.venv/bin/python Phase12/validation/check.py from the repository root using the original Phase11D environment, weights and datasets. Run summarize.py using the same interpreter for analysis from the included arrays alone. docs contains article indices, SHA256 and character offsets. pred contains paired NLL change, TV and agreement for two draws of the experiment per article. bounds contains ln(G/N) for norm, capped box and exact-maximum controls. Bootstrap resamples the 64 paired document means. Numerical outputs are in validation.csv. See protocol.md for fixed criteria.
