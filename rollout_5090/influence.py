"""Descriptive influence diagnostics at the final generation horizon."""
import csv
from pathlib import Path

from .report import FAMILIES, LENGTHS, LAWS, HORIZONS

HERE = Path(__file__).resolve().parent


def compute(paths):
    for family in FAMILIES:
        for n in LENGTHS:
            data = [r for r in paths if r["family"]==family and int(r["n"])==n
                    and int(r["horizon"])==HORIZONS[-1]]
            units = {(i,a) for i in range(1,33) for a in ("target","earlier")}
            values = {}
            for law in LAWS:
                part = [r for r in data if r["law"]==law]
                x = {(int(r["book"]),r["anchor"]):float(r["path_tv"]) for r in part}
                if set(x)!=units or len(part)!=len(units):
                    raise ValueError("Invalid book/anchor pairing")
                values[law] = x
            lin = values["linear"]
            diff = {u:v-values["mean"][u] for u,v in lin.items()}
            loo = [sum(v for (j,a),v in diff.items() if j!=i)/62 for i in range(1,33)]
            total = sum(lin.values())
            yield dict(family=family,n=n,horizon=HORIZONS[-1],
                       max_taylor_contribution_share=max(lin.values())/total if total else 0.,
                       taylor_minus_mean=sum(diff.values())/64,
                       omitted_book_min=min(loo),omitted_book_max=max(loo))


if __name__=="__main__":
    folder = HERE/"results"
    with (folder/"paths.csv").open() as f:
        rows = list(compute(list(csv.DictReader(f))))
    with (folder/"influence.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
