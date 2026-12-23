"""Run the locked Qwen3 experiment. From the repo root: python qwen_5090/run.py"""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

from decode import FIELDS, decode_batch
from inputs import MODEL, REVISION, ROOT, WEIGHTS, prepare, verify
import policies

STUDIES = ("policies", "validation", "256", "512", "1024")
BATCH = 4


def study(model, name, cohort, results):
    held = name == "validation"
    n = 256 if held else int(name)
    keep = cohort["positions"] >= n
    if not held:
        # Complete article pairs only. Never move a target or pad the prefix.
        keep = keep.reshape(-1, 2).all(axis=1).repeat(2)
    ids = [x[-n:] for x, ok in zip(cohort["ids"], keep) if ok]
    targets = cohort["targets"][keep]
    metadata = dict(docs=cohort["docs"][keep], positions=cohort["positions"][keep])
    print(f"{name}: {len(ids)} targets, {int((~keep).sum())} excluded", flush=True)
    qualities, rows, errors, times = [], [], [], []
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for i in range(0, len(ids), BATCH):
        tic = perf_counter()
        x = torch.tensor(ids[i:i+BATCH], device="cuda")
        y = torch.as_tensor(targets[i:i+BATCH], device="cuda")
        q, d, err, full = decode_batch(model, x, y, i, held, check_full=(i == 0))
        if i == 0:
            first_gap = full
        qualities.append(q)
        rows.append(d)
        errors.append(err)
        times.append(perf_counter() - tic)
        done = i + len(x)
        if done in (4, 8, 16, len(ids)) or done % 32 == 0:
            eta = np.median(times[-5:]) * (len(ids) - done) / BATCH
            print(f"{name}: {done}/{len(ids)}, elapsed {sum(times):.1f}s, "
                  f"ETA {eta:.1f}s, replay error {max(errors):.2g}", flush=True)
    q, d = np.concatenate(qualities), np.concatenate(rows)
    if held:
        data = dict(pred=q[:, 1:], bounds=d, native_nll=q[:, 0, 0])
    else:
        data = dict(test_quality=q, rows=d, fields=FIELDS)
    np.savez_compressed(results / f"qwen3_4b_{name}.npz", **metadata, **data)
    stats = dict(targets=len(ids), tokens=n, seconds=perf_counter()-start,
                 batch_seconds=times, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                 max_abs_logprob_error=max(errors), first_batch_full_vs_cached_max_tv=first_gap)
    print(name, {k: v for k, v in stats.items() if k != "batch_seconds"}, flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "tmp")
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    args = parser.parse_args()
    start = perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261224)
    args.results.mkdir(exist_ok=True, parents=True)
    cohorts = prepare(args.cache)
    path = args.cache / "model"
    for i, digest in enumerate(WEIGHTS, 1):
        verify(path / f"model-{i:05}-of-00003.safetensors", digest)
    checked = perf_counter()
    print(f"Inputs verified in {checked-start:.1f}s. Loading {MODEL} in FP32.", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, attn_implementation="eager",
        local_files_only=True, device_map={"": "cuda:0"}, use_safetensors=True,
    ).eval()
    if not all(p.is_cuda and p.dtype == torch.float32 for p in model.parameters()):
        raise RuntimeError("Expected the complete FP32 model on GPU")
    torch.cuda.synchronize()
    info = dict(model=MODEL, revision=REVISION, parameters=model.num_parameters(),
                gpu=torch.cuda.get_device_name(), dtype="float32", tf32=False,
                python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, numpy=np.__version__, transformers=transformers.__version__,
                inputs_seconds=checked-start, load_seconds=perf_counter()-checked,
                batch_size=BATCH, studies={})
    print(info, flush=True)
    for name in args.studies:
        if name == "policies":
            torch.cuda.reset_peak_memory_stats()
            stats = policies.run(model, args.cache, args.results)
            stats.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                         peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            print(name, stats, flush=True)
        else:
            cohort = cohorts["validation" if name == "validation" else "sweep"]
            stats = study(model, name, cohort, args.results)
        info["studies"][name] = stats
        info["elapsed_seconds"] = perf_counter() - start
        (args.results / "timings.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
