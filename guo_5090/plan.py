"""Fixed design shared by the GPU runner and NumPy-only report."""
import itertools

SEEDS = (1701, 1702, 1703)
TASKS = ("recall", "count")
TRAIN = ("guo", "standard")
DEPTHS = (1, 2, 4, 8, 16, 32)
WIDTHS = (64, 128, 256)
# Step count, batch size, context length.
PLAN = ((768, 32, 64), (640, 32, 128), (128, 32, 256))
N_TEST, N_AUDIT, LENGTH = 2048, 32, 256


def design():
    # Each pair is adjacent in the run order.
    return itertools.product(TASKS, WIDTHS, DEPTHS, SEEDS, TRAIN)


def key(task, d, depth, seed, law):
    return f"{task}_w{d}_d{depth}_{seed}_{law}"
