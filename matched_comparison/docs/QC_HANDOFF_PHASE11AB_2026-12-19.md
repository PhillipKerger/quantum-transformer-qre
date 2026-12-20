# QC handoff · 19 December 2026 · Phase 11A–11B

Working root is the matched_comparison directory of the Desktop quantum-transformer-qre repository. The earlier project and Downloads files remain intact. Phase 11 has no commit or remote updates. Start with [README.md](../README.md), [13_matched_comparison.md](13_matched_comparison.md) and [14_cross_family.md](../cross_family/docs/14_cross_family.md).

## State of the evidence

- The initial GPT-2 study locked validation choices on 20 articles and tested once on 18 other articles. At a working limit of +0.10 nat NLL and 0.05 predictive TV relative to each native model, DistilGPT2 t=0.925 missed mean TV and GPT-2 Small t=0.90 passed under ideal attention. Both Top-k choices passed but were slower in this warm CPU implementation.
- For GPT-2 Small, rounded polynomial replay and 435 samples per head led to 0.0511 mean predictive TV. With 15,625 samples the mean fell to 0.0371. This is a classical single-step proxy with a policy-matched exact prefix. No hardware result or full Guo implementation is available.
- The recovered inputs comprised three checkpoint bundles and two corpora. Separate cross-family scripts were written in this run. The three models independently selected t=0.925 on 32 WikiText articles. All three passed news test means on 32 articles. Only OPT-125M cleared both marginal interval upper limits on the temperature branch. Absolute token NLL values across tokenizers are not comparable.
- Keep the row precision diagnostic visible. For Pythia, 68 of 4,608 last-query rows exceeded TV 0.001 between FP32 and FP64 at the selected multiplier. Rerunning QK and softmax in FP64 preserved the aggregate decision. Use cross_family/results/precision_summary.csv for the explicit FAIL flag. The 17 software checks validate consistency, including that flag.
- The centered scheme presumes classical keys and a known query. The reported gate values are sufficient estimates for the loader component only. They include neither a complete decoder nor a hardware cost. The single-row direct baseline remains competitive. The project tests do not establish quantum advantage or impossibility.

## Suggested next experiment

Freeze the existing records and use new documents for confirmatory testing. The two original test cohorts are now exposed. On Pythia L11/H8, quantify whether a bound on shifted scores computed without a complete score scan reduces the normalization penalty. Price building, maintaining and reading the extra information, alongside direct state preparation. The hardest-head cost at exact Z remains extremely high under the current full-interval design. Confirm whether the new bound can actually be encoded as a valid unitary before substituting it for B. Include a repeat with OPT and SmolLM2 as controls. Keep matched outputs separate and charge readout before revisiting hardware throughput.

## Reproduction

Run ./reproduce.sh from matched_comparison for recalculation from logged measurements or ./reproduce.sh --recapture for all model runs. These commands refresh local outputs. Large inputs stay in ignored assets directories. The manifest covers the delivered source and result snapshot. Model asset hashes and original download mappings are stored separately. No external message, repository push, or Overleaf edit was made.
