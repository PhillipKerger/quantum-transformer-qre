# On Limitations and Classical Simulability of Quantum Transformer Architectures

[Read the manuscript](main.pdf) · [Edit the LaTeX source](main.tex)

This is a separate working draft for coauthor review. It develops the
[averaging note](../../../docs/guo-averaging-note.pdf) and draws on the
[coauthors’ draft 4.1](https://github.com/sane-wu-berkeley/quantum-transformer-qre/tree/285715c4e9ce54ca618e85104def25529e02c875/paper/drafts/v4).
The two drafts can be edited independently.

## Reading the argument

Sections 1–3 ask why the scale used to represent a matrix changes the task a head performs. They derive the running-mean approximation and test it on paired retrieval and counting problems. Section 4 follows the information lost by averaging, first through an amplified example and then through two bounds on the amount of information a summary can retain. Section 5 separates the predictive cost of rescaling from the error of simulating a rescaled model. Sections 6–7 distinguish the costs of preparing a state, returning a vector and predicting a token.

The appendix contains longer proofs, protocols and the resource estimates. The bibliography is in `references.tex`. The text uses the author order from draft 4.1 provisionally. Affiliations, funding, disclosures and the venue are left for the authors.

## Build

Run `tectonic main.tex` in this directory. Alternatively, run `pdflatex main.tex` twice or until references settle. The TeX files and two vector figures are sufficient for a standalone build. Set `main.tex` as the root document when uploading the directory to Overleaf.

To redraw the figures from the repository archives, run `python figures.py` here with Python 3.10 or later and ReportLab 4. The script reads the CSV summaries in the fork and needs no model weights or GPU.

## Sources

Measurements come from the [5090 archive at ee49364](https://github.com/PhillipKerger/quantum-transformer-qre/tree/ee49364b1fc17de7203bb9aeb772f0a43b41887d) and [upstream at 285715c](https://github.com/sane-wu-berkeley/quantum-transformer-qre/tree/285715c4e9ce54ca618e85104def25529e02c875). Relative links point to the corresponding files in this checkout.

| Result | Records |
|---|---|
| Table 1 and the full-depth replacements | [Single-head scores](../../../guo_5090/results/scores.csv) and [double-precision checks](../../../guo_5090/results/sensitivity.csv) |
| Figure 1 and the amplified decoder | [Three-run summaries](../../../boundary_5090/results/summary.csv), [head measurements](../../../boundary_5090/results/diagnostics.csv) and [perturbations](../../../boundary_5090/results/perturbations.csv) |
| Table 2 and Appendix E | [Matched settings](https://github.com/sane-wu-berkeley/quantum-transformer-qre/blob/285715c4e9ce54ca618e85104def25529e02c875/Phase15B/results/long_full/matched_cells.csv) and [family winners](https://github.com/sane-wu-berkeley/quantum-transformer-qre/blob/285715c4e9ce54ca618e85104def25529e02c875/Phase15B/results/long_full/winners.csv) |
| Table 3 and fixed-weight tests | [Size comparisons](../../../boundary_5090/results/summary.csv), [paired intervals](../../../boundary_5090/results/paired.csv), [earlier training](../../../training_5090/README.md) and [tighter norms](../../../tight_5090/README.md) |
| Figure 2 and Table 4 | [Qwen](../../../qwen_5090/scale/results/quality.csv), [Gemma](../../../gemma_5090/results/quality.csv) and [small-model replay](https://github.com/sane-wu-berkeley/quantum-transformer-qre/blob/285715c4e9ce54ca618e85104def25529e02c875/Phase13/results/prediction.csv) |
| Table 5 | [Continuation estimates](../../../rollout_5090/results/summary.csv) and [paired intervals](../../../rollout_5090/results/paired.csv) |
| Table 6 | [Four-model validation](../../../qwen_5090/results/validation.csv) and [sampling protocol](../../../Phase12/validation/protocol.md) |
| Section 6 and Appendix G | [Lookup schedule](../../../Phase11D/src/floors.py), [score ranges](https://github.com/sane-wu-berkeley/quantum-transformer-qre/blob/285715c4e9ce54ca618e85104def25529e02c875/Phase15C/score_range_summary.csv) and [resource audit](https://github.com/sane-wu-berkeley/quantum-transformer-qre/tree/285715c4e9ce54ca618e85104def25529e02c875/Phase15C) |

## Points for coauthor review

- Check the two averaging results and the stability assumption for the precise architecture the paper will cover. The theorem about a sequence of layers is conditional. The frozen Qwen and Gemma tests use a distinct score rule.
- Check the scope and attribution of the continuous-summary result, and the randomized lower bound in Appendix D. The memory comparison is exploratory.
- Appendix G retains the two-stage readout calculation developed by Zitian Ni. The earlier CPU timings, simulated match rates and associated intervals are omitted pending the underlying records. The calculation in this draft uses hypothetical rates only.
