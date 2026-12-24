"""CPU-only resource estimates for Qwen3-4B final-position square-root softmax states."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from centered_key.src.oracle import plan
from scale_aware.src.scale_cost import estimate

EPS = 1e-3
WIDTH = 128
ANGLE_LAYERS = 2 * (WIDTH.bit_length() - 1) + 1  # two direction trees and one magnitude
LN10 = np.log(10.0)


def centered(n, B, logZ_lower, logZ, width=WIDTH):
    """Phase 10D SelectSwap budget for a power-of-two head width, per row."""
    if width <= 0 or width & (width - 1):
        raise ValueError("Expected a power of two for head width")
    layers = 2 * (width.bit_length() - 1) + 1
    bits = np.maximum(26, np.ceil(np.log2(4 * layers * np.pi * B / EPS))).astype(int)
    delta = layers * np.pi * B * np.exp2(-bits)
    cost = estimate(n, B, logZ_lower - delta, EPS, route="QSVT", direct=True)
    measured = estimate(n, B, logZ - delta, EPS, route="QSVT", direct=True)
    d = cost["degree"]
    calls = cost["log10_calls_fixed"]
    ccx = np.empty_like(calls)
    for b in np.unique(bits):
        loader = plan(n, width, int(b), cap=512)
        mask = bits == b
        # Each polynomial uses d ordinary signals and one controlled signal.
        per_call = loader["lookup_toffoli"] + loader["extra_control_toffoli"] / (d[mask] + 1)
        ccx[mask] = calls[mask] + np.log10(per_call)
    return dict(angle_bits=bits, degree=d, log10_L=cost["log10_L_fixed"],
                log10_calls=calls, log10_loader_ccx=ccx,
                log10_measured_calls=measured["log10_calls_fixed"])


def bounded(x, low, high, label):
    """Allow only rounding drift in the saved floating-point statistics."""
    clipped = np.clip(x, low, high)
    if not np.allclose(x, clipped, rtol=2e-6, atol=2e-5):
        raise ValueError(f"Inconsistent {label}")
    return clipped


def summarize(n, mode, stats, layers=36, heads=32, width=WIDTH):
    """Summarize one setting with dimensions book, layer, query head, field."""
    if n < 16 or n & (n - 1):
        raise ValueError("Expected a power of two with complete 16-key groups")
    if stats.ndim != 4 or stats.shape[1:] != (layers, heads, 10) or not len(stats):
        raise ValueError(f"Expected [books, {layers}, {heads}, 10] row statistics")
    if not np.isfinite(stats).all():
        raise ValueError("Nonfinite row statistics")
    lo, hi, logZ, B, entropy, pmax, beta, scale, raw_logZ, lower = np.moveaxis(
        stats.astype(float, copy=False), -1, 0
    )
    if (lo > hi).any() or (B <= 0).any() or (beta <= 0).any() or (scale <= 0).any():
        raise ValueError("Check score range and scales. Omit the zero-scale uniform bypass.")
    log_n = np.log(n)
    lo = bounded(lo, -B, B, "centered envelope")
    hi = bounded(hi, -B, B, "centered envelope")
    logZ = bounded(logZ, log_n + lo, log_n + hi, "centered logZ")
    lower = bounded(lower, log_n + lo, logZ, "Jensen bound")
    raw_logZ = bounded(raw_logZ, log_n - beta, log_n + beta, "raw logZ")
    entropy = bounded(entropy, 0, log_n, "entropy")
    pmax = bounded(pmax, 1 / n, 1, "maximum probability")

    metrics = centered(n, B, lower, logZ, width)
    # Oracle controls use measured partition sums, without loader rounding.
    matrix = estimate(n, beta, raw_logZ, EPS, route="LCU")
    matrix_qsvt = estimate(n, beta, raw_logZ, EPS, route="QSVT")
    radius = (hi - lo) / 2
    extrema = estimate(n, radius, logZ - (hi + lo) / 2, EPS, route="QSVT", direct=True)

    # Sum per-book counts in log space to retain the contribution of extreme heads.
    book_ccx = np.logaddexp.reduce(metrics["log10_loader_ccx"] * LN10, axis=(1, 2)) / LN10
    # Undo the common score shift. Near -1 this is an FP32 diagnostic.
    raw_min = lo + (raw_logZ - logZ)
    metrics.update(B=B, beta=beta, entropy=entropy, pmax=pmax, scale=scale,
                   log10_book_loader_ccx=book_ccx,
                   matrix_degree=matrix["degree"], log10_matrix_L=matrix["log10_L_fixed"],
                   log10_matrix_calls=matrix["log10_calls_fixed"],
                   log10_matrix_qsvt_calls=matrix_qsvt["log10_calls_fixed"],
                   log10_extrema_calls=extrema["log10_calls_fixed"])
    summary = dict(n=n, mode=mode, books=len(stats), rows=B.size,
                   negative_linear_row_fraction=float(np.mean(raw_min < -1)),
                   angle_bits_max=metrics["angle_bits"].max())
    for key, values in metrics.items():
        summary[key + "_median"] = np.median(values)
        if key in ("log10_calls", "log10_loader_ccx", "log10_book_loader_ccx"):
            summary[key + "_p95"] = np.percentile(values, 95)
    return summary


def write_summary(results):
    summaries = []
    for path in sorted(results.glob("rows_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            n, modes, stats = int(data["n"].item()), data["modes"], data["stats"]
            if path.stem != f"rows_{n}" or len(set(modes)) != len(modes):
                raise ValueError(f"Inconsistent length or duplicate modes in {path}")
            for mode, rows in zip(modes, stats, strict=True):
                summaries.append(summarize(n, str(mode), rows))
    if not summaries:
        raise ValueError(f"No rows_*.npz settings in {results}")
    with (results / "resources.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=summaries[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(summaries, key=lambda row: row["n"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    write_summary(parser.parse_args().results)
