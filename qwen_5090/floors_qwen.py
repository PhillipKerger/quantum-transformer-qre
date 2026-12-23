"""Phase 11D fixed-schedule count floors for one attention row of width 128."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from centered_key.src.oracle import plan
from Phase11D.src.floors import fixed_calls, levels


def floor(n, width=128):
    """Count scheduled operations under the assumptions in floors.md."""
    h, depth = levels(n), levels(width)
    if n < 256:
        raise ValueError("The Phase 11D floor assumes N >= 256")
    lookup = plan(n, width, 26, cap=512)
    single = lookup["lookup_toffoli"]
    length = fixed_calls(eps=.001)
    # At least one ordinary and one controlled signal per polynomial block.
    loader = length * (2 * single + lookup["extra_control_toffoli"])
    direct = 2 * n - 3
    host = ((2 * width + 4) * n - 1 + 8 * (n - 1)
            + sum((j + 2) * (1 << j) for j in range(h)))
    vector = (4 * width + 5) * n - width - 2
    return dict(
        n=n,
        universal_signal_ccx=width * n // 4 - 8 * (depth + 1),
        template_min_single=single,
        no_cap_min_single=plan(n, width, 26)["lookup_toffoli"],
        min_amplification_length=length,
        min_total_signals=2 * length,
        min_loader_ccx=loader,
        direct_state_gates=direct,
        direct_host_ops=host,
        classic_vector_ops=vector,
        state_gate_ratio=loader / direct,
        state_all_ops_ratio=loader / (direct + host),
        vector_ops_ratio=loader / vector,
        break_even_ccx_per_vector_op=vector / loader,
        break_even_ccx_per_state_op=(direct + host) / loader,
        ccx_per_vector_for_435=loader * 435,
        ccx_per_vector_for_15625=loader * 15625,
        per_row_K64=loader * 64,
        head_width=width,
    )


def generate(results):
    rows = [floor(n) for n in (256, 512, 1024)]
    results.mkdir(exist_ok=True, parents=True)
    with (results / "floors.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    generate(parser.parse_args().results)
