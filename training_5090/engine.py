"""Shared GPU training engine and throughput calibration. Run from the repo root."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from decoder import Decoder, LM_TRAIN, TASK_TRAIN, CURRICULUM, LANGUAGE
from synthetic import batch

HERE = Path(__file__).resolve().parent
TMP = HERE.parent / "tmp"
DEVICE = "cuda"


def configure():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a BF16-capable CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)


def schedule(task, step, total):
    base = .0006 if task == "lm" else .001
    warm = 200 if task == "lm" else 60
    if step < warm:
        return base*(step+1)/warm
    return base*(.55+.45*math.cos(math.pi*(step-warm)/(total-1-warm)))


def init(task, seed, factory=Decoder):
    torch.manual_seed(seed)
    model = factory("paired" if task == "aligned" else task).to(DEVICE)
    if task == "aligned":
        # Same starting Q and K maps, then independent learnable parameters.
        with torch.no_grad():
            for block in model.layers:
                q, k, _ = block.qkv.weight.chunk(3)
                k.copy_(q)
    lr = torch.zeros((), device=DEVICE)
    groups = [dict(params=[p for p in model.parameters() if (p.ndim > 1) == decay],
                   weight_decay=.1 if decay else 0.) for decay in (True, False)]
    opt = torch.optim.AdamW(groups, lr=lr, betas=(.9, .95), eps=1e-8, fused=True, capturable=True)
    return model, opt, lr


class Step:
    """First update eager to initialize Adam. Record the next update, then replay."""
    def __init__(self, model, optimizer, mode, amp=True):
        self.model = model
        self.opt = optimizer
        self.mode = mode
        self.amp = amp
        self.graph = None
        self.it = 0

    def update(self, x, y):
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            logits = self.model(x, self.mode)
            loss = F.cross_entropy(logits.flatten(0, -2), y.flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., foreach=True)
        self.opt.step()
        return torch.stack((loss.detach(), norm))

    def __call__(self, x, y):
        self.it += 1
        if self.it <= 3:
            return self.update(x, y)
        if self.graph is None:
            self.x, self.y = x.contiguous().clone(), y.contiguous().clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.update(self.x, self.y)
        else:
            self.x.copy_(x)
            self.y.copy_(y)
        self.graph.replay()
        return self.out


@contextmanager
def training_stream():
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        yield
    torch.cuda.current_stream().wait_stream(stream)


def pilot(task, mode, stages):
    model, opt, lr = init(task, 505)
    rng = torch.Generator(device=DEVICE).manual_seed(44)
    rows = []
    for updates, b, t in stages:
        step = Step(model, opt, mode)
        torch.cuda.reset_peak_memory_stats()
        n = 30 if task == "lm" else 80
        for i in range(n+10):
            if i == 10:
                torch.cuda.synchronize()
                start = perf_counter()
            lr.fill_(schedule(task, i, 6144))
            if task == "lm":
                tok = torch.randint(8192, (b, t+1), generator=rng, device=DEVICE)
                x, y = tok[:, :-1], tok[:, 1:]
            else:
                x, y = batch(task, b, t, rng, DEVICE)
            metrics = step(x, y)
        torch.cuda.synchronize()
        sec = perf_counter()-start
        if not torch.isfinite(metrics).all():
            raise ValueError("Invalid loss or gradient")
        row = dict(task=task, mode=mode, n=t, batch=b, steps=n, seconds=sec,
                   parameters=sum(p.numel() for p in model.parameters()),
                   tokens_s=int(n*b*t/sec), expected_seconds=updates*sec/n,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30)
        rows.append(row)
        print(task, mode, t, row["tokens_s"], "token/s", round(row["peak_gib"], 2),
              "GiB", round(row["expected_seconds"], 1), "projected seconds", flush=True)
        del step
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE/"results")
    args = parser.parse_args()
    args.results.mkdir(exist_ok=True, parents=True)
    report = dict(**configure(), rows=[])
    with training_stream():
        for task, modes, stages in [("lm", LM_TRAIN, LANGUAGE), ("recall", TASK_TRAIN, CURRICULUM)]:
            for mode in modes:
                report["rows"].extend(pilot(task, mode, stages))
                (args.results/"pilot.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
