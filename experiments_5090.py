"""Reproduce the six follow-up studies sequentially from the repository root.

Prepare the local datasets, control checkpoints and offline model files
following each study's README. This driver performs no downloads.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
PHASES = {
    "sampler": ("sampling_5090/study.py", "sampling_5090/report.py"),
    "guo": ("guo_5090/study.py", "guo_5090/report.py"),
    "retrieval": (
        "boundary_5090/witness.py",
        "boundary_5090/study.py --groups radius escape precision",
        "boundary_5090/assess.py --groups controls radius escape precision",
        "boundary_5090/report.py --groups controls radius escape precision --output tmp/boundary_early",
    ),
    "generation": (
        "-m rollout_5090.run --family qwen",
        "-m rollout_5090.run --family gemma",
        "-m rollout_5090.report",
    ),
    "language": (
        "boundary_5090/study.py --groups language",
        "boundary_5090/assess.py --groups language",
        "boundary_5090/report.py --groups controls language --tasks lm --output tmp/boundary_40m",
    ),
    "scale": (
        "boundary_5090/study.py --groups scale",
        "boundary_5090/assess.py --groups scale",
        "boundary_5090/report.py",
    ),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phases",nargs="+",choices=PHASES,default=list(PHASES))
    p.add_argument("--gemma-python",type=Path,help="Separate Gemma Python environment")
    p.add_argument("--gemma-packages",type=Path,help="Optional Gemma-only dependency directory")
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    out = ROOT/"tmp"/"study_timings.jsonl"
    if not args.dry_run:
        out.parent.mkdir(parents=True,exist_ok=True)
    for phase in args.phases:
        for script in PHASES[phase]:
            gemma = script.endswith("--family gemma")
            python = str(args.gemma_python.resolve()) if gemma and args.gemma_python else sys.executable
            env = dict(os.environ,HF_HUB_OFFLINE="1",PYTHONUNBUFFERED="1")
            if gemma and args.gemma_packages:
                old = env.get("PYTHONPATH","")
                env["PYTHONPATH"] = str(args.gemma_packages.resolve())+(os.pathsep+old if old else "")
            print("Running" if not args.dry_run else "Planned",phase,script,flush=True)
            if args.dry_run:
                continue
            stamp = datetime.now(timezone.utc).isoformat()
            start = perf_counter()
            process = subprocess.run([python,*script.split()],cwd=ROOT,env=env)
            record = dict(phase=phase,script=script,utc_start=stamp,
                          seconds=perf_counter()-start,exit=process.returncode)
            with out.open("a",encoding="utf8") as f:
                f.write(json.dumps(record)+"\n")
            print("Elapsed",record,flush=True)
            process.check_returncode()


if __name__=="__main__":
    main()
