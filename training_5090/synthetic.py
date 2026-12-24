"""On-device data for selective associative recall and a counting control."""
import torch


VOCAB = 512
CLASSES = {"recall": 16, "count": 8}
LENGTHS = (64, 128, 256, 512, 1024)
N_KEYS = 256
VALUE = N_KEYS  # Value IDs are 256 through 271.
OPEN, CLOSE, UNMARKED, MARKED, COUNT = range(272, 277)


def _permutations(rows, columns, generator, device):
    # A rank permutation, even if two random draws tie. No row-wise Python loop.
    return torch.rand((rows, columns), generator=generator, device=device,
                      dtype=torch.float32).argsort(dim=1)


def batch(task, batch_size, length, generator, device):
    """Return input IDs [B, N] and a final-position class [B], both torch.long.

    Supply a torch.Generator on the same device. Its state advances on every
    call. Use separate generators for training, validation and testing.
    """
    if task not in CLASSES or length not in LENGTHS or batch_size < 1:
        raise ValueError("Expected recall or count, a supported length and a positive batch size")
    x = torch.empty((batch_size, length), dtype=torch.long, device=device)
    if task == "recall":
        pairs = length // 4
        keys = _permutations(batch_size, N_KEYS, generator, device)[:, :pairs]
        # Every example contains exactly pairs/16 copies of each class.
        values = _permutations(batch_size, pairs, generator, device).remainder_(CLASSES[task])
        slot = torch.randint(pairs, (batch_size, 1), generator=generator, device=device)
        x[:, 0::4] = OPEN
        x[:, 1::4] = keys
        x[:, 2::4] = values + VALUE
        x[:, 3::4] = CLOSE
        x[:, -1:] = keys.gather(1, slot)
        y = values.gather(1, slot).squeeze(1)
    else:
        positions = length // 2
        y = torch.randint(CLASSES[task], (batch_size,), generator=generator, device=device)
        # Class c has marked proportion (2c+1)/16, exactly representable at all lengths.
        number = (2*y[:, None] + 1) * (positions // (2*CLASSES[task]))
        ranks = _permutations(batch_size, positions, generator, device)
        x[:, 0::2] = torch.where(ranks < number, MARKED, UNMARKED)
        x[:, 1::2] = CLOSE
        x[:, -1] = COUNT
    return x, y
