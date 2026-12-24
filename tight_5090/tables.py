"""LaTeX fragments for the paired training study, using booktabs."""
import argparse
import csv
from pathlib import Path

if __package__:
    from .report import HERE, LENGTHS, laws
else:
    from report import HERE, LENGTHS, laws


def name(law):
    if law.startswith("t"):
        return f"${int(law[1:])/1000:g}" + r"\times$"
    return {"mean":"Mean", "guo":"FF", "standard":"Standard"}.get(law,law)


def table(dest, title, align, columns, rows):
    with dest.open("w",newline="",encoding="utf8") as f:
        print("%",title,file=f)
        print(r"\begin{tabular}{" + align + "}", r"\toprule", sep="\n",file=f)
        print(" & ".join(columns), r"\\", file=f)
        for row in rows:
            if row is None:
                print(r"\midrule",file=f)
            else:
                print(" & ".join(row),r"\\",file=f)
        print(r"\bottomrule",r"\end{tabular}",sep="\n",file=f)


def render(folder, dest):
    with (folder/"summary.csv").open() as f:
        data = {(r["task"],r["trained"],r["inference"],int(r["n"])):r for r in csv.DictReader(f)}
    syn = []
    for task,label in [("paired","Paired"),("aligned","Aligned"),("count","Counting")]:
        syn.append(None)
        for law in laws(task):
            values = [100*float(data[task,law,"trained",n]["accuracy"]) for n in LENGTHS]
            syn.append([label,name(law),*(f"{v:.2f}" for v in values)])
    table(dest/"retrieval.tex", "Test accuracy (percent), mean over 3 seeds. S denotes a spectral estimate.",
          "llrrrrr", ["Task","Attention",*map(str,LENGTHS)], syn)
    lm = [None]
    for law in laws("lm"):
        base, linear, mean = [data["lm",law,k,256] for k in ("trained","taylor","mean")]
        def metric(row, field, pattern):
            return format(float(row[field]),pattern)
        swaps = ["---"]*3 if law=="mean" else [
            metric(linear,"tv",".8f"),linear["flips"],metric(mean,"tv",".8f")]
        lm.append([name(law),metric(base,"nll",".5f"),metric(base,"perplexity",".2f"),
                   f"{100*float(base['accuracy']):.2f}",*swaps])
    table(dest/"language.tex", "WikiText-103. Accuracy in percent. Linear uses a positivity guard outside FF/FS/SF/SS. Flips pooled over 3 seeds.",
          "lrrrrrr",["Attention","NLL","PPL","Accuracy","Linear TV","Flips","Mean TV"],lm)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE/"results")
    args = p.parse_args()
    render(args.results,args.results)
