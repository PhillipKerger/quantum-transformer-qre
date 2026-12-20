# QC handoff · 2026-12-19

Phase 11C ran on the existing three local 11B checkpoints. Frozen 32-article calibration, 64 new news articles, one matched target, 256 tokens. The original Mac repository was read-only. Source, observations and the offline report are in this separate package.

The main finding is that the normalization penalty can be reduced by changing the factorization of a given score. The Pythia L11/H8 paired median bound ratio was 48.61. Its selected-head all-layer loader budget at t=0.925 remains log10 CCX 104.91. The mean predictive TV was 0.05230, above the chosen 0.05. At native t=1 the corresponding loader figure is 110.56. Pythia also retained a row precision failure at 151/9,216 rows. OPT and SmolLM2 passed both prediction limits at t=0.925. Budget medians fell for all models, but the SmolLM2 95th percentile rose from 18.56 to 19.12 in log10 units.

Read Phase11C.html, README.md, results/quality_summary.csv, results/cost_summary.csv and results/hybrid_summary.csv first. Keep the t=1 supplement separate. The next test should use fresh documents and a frozen tail-aware selection objective that accounts for actual input construction, direct preparation, key updates, and readout. The present estimand is a loader component under a known classical input contract. Do not infer an overall quantum speedup or a general lower bound.
