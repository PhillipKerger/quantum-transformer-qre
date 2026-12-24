"""Pilot and matched training for tighter normalization and logit multipliers."""
import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from norms import Law

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"training_5090"))
from decoder import SEEDS, CURRICULUM, LANGUAGE
from engine import TMP, configure, training_stream, pilot
from train import run, lm_data

NORMS = ("FS", "SF", "SS")
MULT = ("t008","t031","t125","t250","t500","t750","t925")
CONTROLS = ("standard", "guo", "mean")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TMP/"tight_models")
    p.add_argument("--cache", type=Path, default=TMP/"training_text")
    p.add_argument("--results", type=Path, default=HERE/"results")
    p.add_argument("--tasks", nargs="+", choices=["paired","aligned","count","lm"], default=["paired","aligned","count"])
    p.add_argument("--modes", nargs="+", choices=NORMS+MULT, default=NORMS+MULT)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    env = configure()
    with training_stream():
        if args.pilot:
            rows = []
            for task, stages in (("recall", CURRICULUM), ("lm", LANGUAGE)):
                for name in (*NORMS, "t500"):
                    law = Law(name)
                    for row in pilot(task, law, stages):
                        row["mode"] = name
                        rows.append(row)
                    (args.results/"pilot.json").write_text(json.dumps(dict(**env, rows=rows), indent=2)+"\n")
            return
        for task in args.tasks:
            tokens = lm_data(args.cache) if task == "lm" else None
            for name in args.modes:
                for seed in SEEDS:
                    run(task, name, seed, tokens, args.folder, env, attention=Law(name))
                    gc.collect()
                    torch.cuda.empty_cache()
    print("Completed", args.tasks, "in", round(perf_counter()-start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
