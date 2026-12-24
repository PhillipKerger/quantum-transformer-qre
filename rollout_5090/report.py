"""Summarize all held-out paths with paired prompt and book resampling."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FAMILIES = ("qwen", "gemma")
LABEL = {"qwen": "Qwen3-4B", "gemma": "Gemma 4 E4B", "linear": "Taylor", "mean": "Mean"}
LENGTHS = (1024, 4096)
HORIZONS = (1, 16, 64, 128, 256, 512, 1024)
LAWS = ("linear", "mean")
METRICS = ("greedy_survival", "greedy_prefix", "greedy_match", "conditional_tv",
           "conditional_kl", "conditional_top1", "path_kl", "path_tv", "coupled_survival",
           "coupled_prefix")
DISTINCT = ("exact_distinct", "alternate_distinct")
RESAMPLES = 10_000
SEED = 784319


def rows(meta, records, distinct):
    if meta["steps"] != HORIZONS[-1]:
        raise ValueError("Require complete 1024-token test rollouts")
    for j in range(meta["batch"]):
        book, second = divmod(meta["start"] + j, 2)
        for i, law in enumerate(LAWS):
            match, tv, kl, accept, top1, ratio = records[:, i, j].T
            fail = np.flatnonzero(match == 0)
            lcp = int(fail[0]) if fail.size else len(match)
            survival = np.exp(np.cumsum(accept))
            log_ratio = np.cumsum(ratio)
            for h in HORIZONS:
                complete = h == len(match)
                yield dict(family=meta["family"], n=meta["n"], book=book+1,
                           anchor="earlier" if second else "target", law=law, horizon=h,
                           greedy_survival=int(lcp >= h), greedy_prefix=min(lcp, h),
                           first_mismatch=lcp+1 if lcp < h else "",
                           greedy_match=match[:h].mean(), conditional_tv=tv[:h].mean(),
                           conditional_kl=kl[:h].mean(), conditional_top1=top1[:h].mean(),
                           path_kl=kl[:h].sum(), log_path_ratio=log_ratio[h-1],
                           path_tv=-np.expm1(min(log_ratio[h-1], 0.0)),
                           coupled_survival=survival[h-1], coupled_prefix=survival[:h].sum(),
                           exact_distinct=int(distinct[0, j]) if complete else "",
                           alternate_distinct=int(distinct[i+1, j]) if complete else "")


def extract(work, out):
    from .run import restore
    from .prompts import HASHES, N_PROMPTS
    paths, timings, parity, sensitivity, settings = [], [], [], [], []
    for family in FAMILIES:
        for split in ("validation", "test"):
            directory = work / split / family
            if split == "validation" and not directory.exists():
                continue
            for n in LENGTHS:
                cursor, spec = 0, None
                for f in sorted(directory.glob(f"n{n:04}_batch*.npz")):
                    m, records, distinct, timing, checks = restore(f)
                    if (m["family"], m["split"], m["n"], m["start"], m["prompts"]) != (
                            family, split, n, cursor, HASHES[f"{family}_{split}"]):
                        raise ValueError(f"Invalid or incomplete schedule at {f}")
                    common = {k:v for k, v in m.items() if k != "start"}
                    if spec is not None and common != spec:
                        raise ValueError("Mixed configurations within a cell")
                    spec = common
                    if (len(checks) != (12 if cursor == 0 else 0)
                            or not all(c["max_tv"] <= .001 for c in checks)):
                        raise ValueError("Incomplete or failed cache validation")
                    key = dict(family=family, split=split, n=n, start=cursor,
                               batch=m["batch"], steps=m["steps"])
                    timings.append(dict(**key, **timing))
                    parity.extend(dict(**key, **c) for c in checks)
                    if checks:
                        sensitivity.extend(check_signal(key, checks, records))
                    if split == "test":
                        paths.extend(rows(m, records, distinct))
                    cursor += m["batch"]
                if cursor != N_PROMPTS[split]:
                    raise ValueError(f"Incomplete {family} {split} at n={n}")
                settings.append(spec)
    write(out / "paths.csv", paths)
    write(out / "timings.csv", timings)
    write(out / "parity.csv", parity)
    write(out / "sensitivity.csv", sensitivity)
    (out / "environment.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf8")


def check_signal(key, checks, records):
    """Triangle-inequality sensitivity for these same sampled-path rows."""
    blocks = {(r["first"], r["last"]) for r in checks}
    for first, last in sorted(blocks):
        sample = {r["law"]:r["mean_tv"] for r in checks
                  if (r["first"], r["last"], r["path"]) == (first, last, "sample")}
        for i, law in enumerate(LAWS):
            signal = records[first-1:last, i, 0, 1].mean()
            bound = sample["exact"] + sample[law]
            yield dict(**key, first=first, last=last, law=law, observed_tv=signal,
                       exact_cache_tv=sample["exact"], alternate_cache_tv=sample[law],
                       absolute_bound=bound, relative_bound=bound/signal if signal else "",
                       fresh_tv_lower=max(signal-bound, 0.), fresh_tv_upper=min(signal+bound, 1.))


def write(path, entries):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=entries[0], lineterminator="\n")
        w.writeheader()
        w.writerows(entries)


def load_rows(path):
    groups = {}
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            h, law = int(r["horizon"]), r["law"]
            key = r["family"], int(r["n"]), h, law
            unit = int(r["book"]), r["anchor"]
            if unit in groups.setdefault(key, {}):
                raise ValueError("Duplicate prompt")
            values = [float(r[m]) for m in METRICS + (DISTINCT if h == 1024 else ())]
            alive, prefix, match, tv, kl, top1, path_kl, path_tv, coupled, cprefix = values[:10]
            llr = float(r["log_path_ratio"])
            if (not np.isfinite(values + [llr]).all() or alive != int(prefix == h)
                    or r["first_mismatch"] != ("" if alive else str(int(prefix)+1))
                    or not 0 <= prefix <= h*match+1e-9 <= h+1e-8
                    or not (0 <= tv <= 1 and 0 <= top1 <= 1 and kl >= 2*tv**2 - 1e-11)
                    or abs(path_kl - h*kl) > 1e-9
                    or abs(path_tv + np.expm1(min(llr, 0.0))) > 1e-12
                    or not 0 <= coupled <= 1-path_tv+1e-12
                    or not h*coupled-1e-8 <= cprefix <= h+1e-8
                    or not all(1 <= x <= h for x in values[10:])):
                raise ValueError(f"Inconsistent row {key} {unit}")
            groups[key][unit] = values
    if len(groups) != len(FAMILIES)*len(LENGTHS)*len(HORIZONS)*len(LAWS):
        raise ValueError("Unexpected group count")
    return groups


def summarize(path):
    groups = load_rows(path)
    units = [(i, anchor) for i in range(1, 33) for anchor in ("target", "earlier")]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, 32, size=(RESAMPLES, 32))
    weights = np.stack([(draws == i).sum(1) for i in range(32)], axis=1) / 32

    def estimate(x):
        # Average both anchors first. Reuse resampled book counts for *all*
        # models, lengths and contrasts to keep paired units together.
        books = x.reshape(32, 2, -1).mean(1)
        lo, hi = np.quantile(weights @ books, [.025, .975], axis=0)
        item = {}
        for i, mean in enumerate(books.mean(0)):
            name = (METRICS+DISTINCT)[i]
            item.update({name: mean, name+"_lo": lo[i], name+"_hi": hi[i]})
        if x.shape[1] == len(METRICS):
            for name in DISTINCT:
                item.update({name:"", name+"_lo":"", name+"_hi":""})
        return item

    summary, contrasts = [], []
    for family in FAMILIES:
        for n in LENGTHS:
            for h in HORIZONS:
                key = dict(family=family, n=n, horizon=h, books=32, prompts=64)
                pair = {}
                for law in LAWS:
                    group = groups[family, n, h, law]
                    if group.keys() != set(units):
                        raise ValueError("Missing prompt or unexpected prompt index")
                    x = pair[law] = np.array([group[u] for u in units])
                    summary.append(dict(**key, law=law, greedy_survivors=int(x[:, 0].sum()),
                                        **estimate(x)))
                contrasts.append(dict(**key, contrast="linear-minus-mean",
                                      **estimate(pair["linear"] - pair["mean"])))
    return summary, contrasts


def table(summary):
    lines = [r"\begin{tabular}{lrrlrrrrr}", r"\hline",
             r"Model & $n$ & $T$ & Rule & Greedy & Step TV & Path KL & Path TV & Coupled \\",
             r"\hline"]
    for r in summary:
        if r["horizon"] not in (256, 1024):
            continue
        lines.append(f"{LABEL[r['family']]} & {r['n']} & {r['horizon']} & {LABEL[r['law']]} & "
                     f"{r['greedy_survivors']}/64 & {r['conditional_tv']:.3g} & "
                     f"{r['path_kl']:.3g} & {r['path_tv']:.4f} & {r['coupled_survival']:.4f}"
                     + r" \\")
    return "\n".join(lines + [r"\hline", r"\end{tabular}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-public", action="store_true", help="Use only the released paths CSV")
    parser.add_argument("--work", type=Path, default=HERE.parent / "tmp/rollout_work")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.from_public:
        extract(args.work, args.out)
    summary, contrasts = summarize(args.out / "paths.csv")
    write(args.out / "summary.csv", summary)
    write(args.out / "paired.csv", contrasts)
    tex = table(summary)
    (args.out / "table.tex").write_text(tex, encoding="utf8")
    print(tex)


if __name__ == "__main__":
    main()
