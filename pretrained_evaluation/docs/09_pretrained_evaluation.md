# Phase 8: Frozen pretrained DistilGPT2 A/B/C intervention

**Date** 2026-12-19 · **Researcher** Sane Wu · **Status** Completed exploratory paired pilot; not a publication-grade replication of Guo's circuit.

## 1. Research design

Question: can classical mean pooling closely emulate Guo-scaled attention when inserted into a real pretrained Transformer, and does that scaling retain the utility of conventional attention with frozen weights?

- Model: `distilbert/distilgpt2`, immutable revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`, 6 layers, 12 heads/layer, model width 768, head width 64. Safetensors SHA-256 `e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b`. Only the model's frozen, original weights were used.
- Data: `Salesforce/wikitext`, WikiText-2 raw test parquet; revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Parsed 62 top-level articles; 58 contained >=1025 tokenizer tokens. Sampled 20 distinct eligible articles using seed 20261219, one held-out target position per article. The same target is evaluated at five nested, independently evaluated prefixes: N=64,128,256,512,1024. 100 paired observations and 300 A/B/C forward passes, not 100 independent documents. No training/fine-tuning. Results are conditional on long articles and on the sampling scheme, not a population estimate for all Wikipedia text.
- Software: PyTorch 2.7.1, Transformers 4.51.3, CPU float32, inference and evaluation mode. Source checkpoint identity/bytes, test corpus and software versions verified. A manual explicit forward through stock GPT-2 modules was compared against native eager attention. All logits exactly matched at four test lengths (1, 17, 64, 256); at 1024, last-token logits also exactly matched. Seven unit tests pass. Float64 check uses first three pilot anchors and lengths 64/256/1024.
- Model contract: GPT-2/DistilGPT2 uses pre-LN, learned affine projections, biases, positional embeddings, multihead attention, output projection and residual connections. Guo et al. v3 Appendix B specifies an idealized block-encoded Transformer with a particular normalization and post-LN formulation. Thus this is a **pretrained perturbation diagnostic** that isolates the change in attention scaling, not a faithful implementation of the entire quantum architecture or a conclusion about a retrained architecture.

## 2. Mathematically valid affine scaling

For each actual pre-attention LayerNorm output X in a given layer, augment by a column of ones: S_tilde=[X,1]. The GPT-2 fused affine Q/K/V projections are represented per head by W_tilde=[W;b^T], so Q=S_tilde W_tilde_q exactly (similarly K,V). Bias is neither dropped nor rescaled. In A, retain standard stock scale and causal mask. In B, use

    alpha_s^2 = ||S_tilde||_F^2,
    alpha_w,h^2 = max(||W_tilde_q,h||_F^2, ||W_tilde_k,h||_F^2, ||W_tilde_v,h||_F^2),
    z_jk,h = (q_j,h k_k,h^T)/(alpha_s^2 alpha_w,h^2).

Frobenius norms upper-bound spectral norms and therefore these are valid subnormalizations; the headwise choice is an explicitly declared multihead extension. It is not the tightest possible encoding. We do not normalize X to unit rows or alter learned biases. In C, replace each head's output with the exact causal prefix mean of the original projected values. Wq/Wk are not used to calculate C's output (the reference implementation currently forms fused Q/K/V for parity simplicity, so no optimized runtime claim is made). All modes share the identical checkpoint, token inputs, position embeddings, MLP and final vocabulary projection.

For B, a denominator calculated from the complete supplied prefix can contain information about later positions within that supplied prefix. Therefore we **do not** use B's earlier logits as causal predictions, and we never include the held-out target in that prefix. At every length, we restart a forward pass from the corresponding prefix. This avoids using information beyond the target's conditioning set. It does not make per-position teacher-forced B outputs jointly causal; this is why ordinary all-position corpus perplexity is not reported. The five lengths use reset local positions (0..N-1); length comparisons may include positional effects. In particular, the A NLL increase at N=1024 could reflect the final learned positional embedding and this sampling design; do not infer that longer context intrinsically hurts.

Reference: Guo et al., *Quantum Transformer: Accelerating model inference via quantum linear algebra*, arXiv:2402.16714v3, Appendix B Problem 1 and Theorem S9, https://arxiv.org/pdf/2402.16714v3. GPT-2 implementation reference: https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/gpt2/modeling_gpt2.py .

## 3. Results

From `results/pilot20/summary.json` (one target per document per N; mean over 20 paired observations at that N). NLL is natural-log loss. The table reports predictive-distribution TV **after full rollout**, not just attention-weight similarity.

| N | A NLL | B NLL | C NLL | B−A NLL | A/B predictive TV | B/C predictive TV | B/C top-1 agreement |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4.706 | 12.624 | 12.624 | 7.918 | 0.8922 | 5.793e-6 | 100% |
| 128 | 4.298 | 12.766 | 12.766 | 8.468 | 0.8777 | 3.433e-6 | 100% |
| 256 | 4.164 | 13.102 | 13.102 | 8.939 | 0.8830 | 2.602e-6 | 100% |
| 512 | 4.135 | 11.524 | 11.524 | 7.388 | 0.8706 | 2.345e-6 | 100% |
| 1024 | 8.096 | 10.931 | 10.931 | 2.834 | 0.9761 | 2.201e-6 | 100% |

- B NLL exceeded A in 98/100 document-length pairs. These are correlated across length; do not treat them as 100 independent Bernoulli trials. B and C produced identical top-one predicted token in all 100 pairs, but neither correctly predicted the held-out target in any pair. A top-one accuracy at N=256 was 25% (5/20), and 30% at N=512. This is only a small frozen-model target sample.
- At N=256, B/C mean relative final-hidden L2 was 2.537e-6, and mean per-layer/head attention TV from uniform was 7.717e-7 in B versus 0.770 in A. Full-model B/C predictive TV maximum across all 100 pairs was 1.08146e-5. Largest absolute B/C NLL difference was 8.01287e-5 nats.
- Exploratory paired document bootstrap at N=256 yielded a B−A NLL interval [7.526, 10.299] nats (2,000 resamples). This is a descriptive uncertainty check, not a preregistered equivalence test; no multiple-length significance test is claimed. At N=1024, tiny B/C NLL differences may appear nonzero but have negligible practical magnitude at the observed precision. We do not report that as a meaningful statistical utility advantage.
- Numerical audit: 1024 last-position A logits exactly matched native stock model. In float64 on the first three predetermined anchors at N=64/256/1024, B/C predictive TV stayed at or below 8.614e-6 and all nine top-one predictions agreed. Float64 validates the order of magnitude, though float32 noise contributes to exact differences at ~1e-6. It does not validate every example in float64.
- All 100 observations, 14,400 head diagnostics, 3,600 layer diagnostics, and the numerical audit are preserved. The reported exp(mean NLL) is **sampled-target perplexity**, not full-corpus benchmark PPL. This distinction is crucial with a single target per article.

## 4. Interpretation and limitations

The pilot supports two distinct conclusions in this explicitly chosen loading regime: (a) the existing pretrained model's behavior is highly sensitive to replacing standard temperature with Guo-type scaling; (b) removing attention content dependence altogether produces almost indistinguishable outputs from that scaled model. This makes the prior analytical near-uniformity result empirically relevant in a real checkpoint. However, these findings do not show that the Guo architecture, if trained or differently normalized, cannot perform useful language modeling. Frobenius loading can be much looser than tight spectral or structured encodings, and GPT-2 pre-LN is not the paper's idealized post-LN block. Nor does testing fixed weights establish classical vs quantum algorithmic complexity advantage or hardware cost.

## 5. Next scientific steps

1. Audit normalization dependence: test tight spectral subnormalizations, shared/headwise factors, and input loading costs, with rigorous numerical margins. This separates a Frobenius-loading bottleneck from a universal attention mechanism limitation. Sweep temperature continuously between B and A, with the same paired targets, and locate the practical utility/mean-emulation tradeoff.
2. Evaluate independent additional held-out anchors (cluster by document; predeclare NLL/TV equivalence margins and correction strategy) and a second checkpoint, e.g. GPT-2 Small. Compare at matched absolute positions, or exclude the 1024 positional-edge case in a robustness run. Implement a true multi-target last-token evaluator rather than treating noncausal earlier positions as valid. Evaluate labeled retrieval as separate task.
3. Only then consider a separately trained paper-contract architecture and C surrogate. Do not use frozen-weight ablation to claim representational impossibility.
4. Align the eventual classical performance/precision requirement with the quantum oracle ledger and postselection/readout. Until the scale and task are agreed, earlier physical estimates remain conditional and unaudited.
