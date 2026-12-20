# Quantum transformer research — handoff

**Date:** 2026-12-19. **Researcher:** Zhijin (Sane) Wu. **Advisor:** Phillip Kerger. **Collaborator:** Zitian Ni.

## Working directory and integration

The desired project root is `/Users/sanewu/Desktop/Quantum Computing`. The original Git repository is `/Users/sanewu/Desktop/Quantum Computing/quantum-transformer-qre`. At the time of this handoff its HEAD was `3f242993745c4d7f8be2bd4a5be0e0c76f58043b`, and its working tree was clean. The old session could read the repository but could not write to Desktop. The user has now configured Quantum Computing as the primary folder of the QC project, with the old QC directory as a secondary folder. In the new local chat, verify write access by creating and removing a temporary test file before integrating anything.

The latest research package is staged in `/Users/sanewu/Documents/ChatGPT/QC/mean_pooling_followup`. A verified portable archive is `/Users/sanewu/Documents/ChatGPT/QC/QuantumTransformer_MeanPooling_Followup.zip`. Read the package README and analytical report first. If the new session has sufficient permissions, compare the original repository's current HEAD/status and integrate this package additively, preserving all existing work. Do not overwrite existing files, commit, push, or modify Overleaf without permission. The original repository and Overleaf were not modified during this latest follow-up.

## Research objective and advisor's directions

The target is Guo et al., [Quantum Transformer, arXiv:2402.16714v3](https://arxiv.org/html/2402.16714v3). Estimate its resources for LLM inference and distinguish meaningful quantum advantage from implementation assumptions or an easier classical problem.

Phillip's December 8 email asks us to investigate:

1. Whether the modified attention scaling makes attention so close to uniform that a classical mean surrogate efficiently reproduces the computation.
2. Whether that scaling is necessary for the quantum construction, or can be repaired without sacrificing useful quantum advantage.
3. Whether a resulting classical architecture has any practical merit, as a separate, speculative research question.
4. How to reconcile Sane's direct resource ledger with Zitian's CPU-time-budget approach; consider optimistic, neutral and pessimistic physical hardware scenarios after clarifying algorithmic assumptions.

## Previous resource-estimation sprint (Phases 1–6)

The original repo contains the IO contract, stage-by-stage algorithm map, oracle-call/resource ledger, Python logical estimator (29 tests), initial physical mapping (6 additional tests), team-comparison checklist and LaTeX report. The user reports the physical mapping estimated about 7e8 physical qubits and 430 years for one GPT-2-scale output state under free QRAM, error rate 1e-3 and a 1 microsecond code cycle. These figures, classical GPU crossover estimates, precision claims and earlier exponential-cost claims have NOT been independently re-audited in the latest follow-up. Do not present them as established conclusions without checking assumptions. Key baseline distinctions: single-token quantum output state versus a classical vector; full model propagation and readout; QRAM and input preparation; logical versus physical qubits; correct reassociated single-query classical cost.

Original repo starting files:

- `docs/01_io_contract.md`, `docs/02_algorithm_map.md`, `docs/03_resource_ledger.md`
- `docs/04_team_sync_brief.md`, `docs/05_physical_estimate.md`
- `src/estimator.py`, `src/physical.py`, `src/benchmarks.py`, tests, results and LaTeX report.

## Latest completed follow-up: classical mean surrogate

Detailed proofs: `mean_pooling_followup/docs/06_mean_pooling_followup.md`. Four-page summary: `mean_pooling_followup/results/mean_pooling_followup.pdf`. Code and reproducible experiments under `src/`; tables and JSON/CSV/figures under `results/`.

- For a finite allowed attention support of size m, centered logit L2 norm r, and range R: TV(p,u) <= (exp(r)-1)/(2 sqrt(m)); also TV(p,u) <= tanh(R/4). Here p is softmax and u is uniform on the allowed support.
- For unit-norm input rows, global Frobenius loading alpha_s = ||S||_F = sqrt(N), common valid weight subnormalization alpha_w, and Guo denominator alpha_0 = alpha_s^2 alpha_w^2, every score magnitude is <= 1/N. Thus TV(p,u) <= tanh(1/(2N)) and the raw attention-output error is <= 2 ||W_v||_2 tanh(1/(2N)) <= ||W_v||_2/N. The inverse-N order is tight. This requires explicit loading assumptions and the same global denominator; causal-prefix-specific encodings may give O(1/m) instead.
- Near-uniform attention does NOT imply close final output states. Residual cancellation followed by the paper's idealized LayerNorm can amplify a vanishing perturbation arbitrarily. A valid d=3 construction has TV about 1.22e-4, attention-output error 3.05e-5, and final-state trace distance 0.999998 at N=256. It is intentionally ill-conditioned, not evidence of trained-LLM behavior.
- Sufficient stability certificate: if centered residual norms gamma1/gamma2 at the two idealized post-LayerNorm stages are sufficiently large and the attention error is delta, the block-state L2 error is <= min(2, 4 K delta/(gamma1 gamma2)), with K = 1 + ||M1||_2 ||M2||_2 L_GELU and suitable nonvanishing-margin conditions. Explicit conditions/proof are in the report. Multilayer propagation and realistic LayerNorm require separate treatment.
- Classical mean surrogate: average allowed embeddings first, then apply W_v. For one query O(md+d*d_v), with dense FFN added separately. Exact reassociated attention already has similar single-query asymptotic order, so mean substitution is NOT by itself a single-query asymptotic speedup. It removes quadratic attention work for all rows and supports online prefix sums.
- Temperature restoration: beta >= 2N artanh(tau) is necessary for TV >= tau under the same assumptions. This is a mathematical scaling condition, NOT an exponential gate lower bound. Need an audit of the actual quantum construction, approximation interval, subnormalization and amplification costs.

Validation: 17 unit tests passed; 360 synthetic attention rows, 48 complete random blocks (all certificates passed), aligned tight-order examples, temperature sweep and adversarial cancellation examples. Maximum final-state L2 error in the 48 random blocks was about 0.000126. The synthetic pilot is not a real model experiment. No trained LLM performance, GPU timing, or quantum hardware resource conclusions were validated in this follow-up. Novelty against the literature has not been verified.

Reproduce from the package directory with:

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/sanewu/analytics/.venv/bin/python -m unittest discover -s src -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 /Users/sanewu/analytics/.venv/bin/python src/run_experiments.py
```

The above environment had NumPy and Matplotlib; default Python lacked them. The package archive includes a SHA-256 manifest. Do not confuse the synthetic reference implementation with a quantum circuit simulator.

## Next research steps, in priority order

1. Verify Desktop access, integrate additive follow-up, read the actual report and run its tests. Preserve the original research record and qualify earlier claims rather than silently rewriting them.
2. Design a controlled classical evaluation of (A) conventional scaled dot-product attention, (B) Guo-scaled attention, and (C) its masked mean surrogate. Match B/C weights, normalization, residuals, masks and inputs; separately document architectural differences from A. Distinguish faithful paper-model experiments from pretrained-model perturbation diagnostics (for example GPT-2's pre-LN architecture is not the paper's idealized post-LN block). Inspect locally available checkpoints/dependencies before downloading or installing anything.
3. Measure per-head TV, raw attention error, normalization margins, layerwise hidden-state/state fidelity or cosine error, logits, predictive-distribution distance and task/perplexity impact. Compare B vs C for emulation, A vs B for the effect of modified scaling. Use multiple sequence lengths and appropriate controls. A negative result is informative.
4. Audit whether less uniform attention can be obtained in the actual quantum algorithm without an unacceptable cost: track encoding factors, approximation domain, oracle/gate counts, postselection and amplification under temperature changes. Do not assume that a loose exponential upper bound proves impossibility.
5. Compare the two team resource-estimation methods using the existing checklist, align IO contracts and assumptions, and only then conduct physical scenario sensitivity analysis.

The user prefers brief, professional and critical explanations, often in Chinese, with all project files inside the Desktop Quantum Computing folder once writable.
