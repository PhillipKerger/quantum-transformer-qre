"""CPU reference checks for the synthetic task generator."""
import unittest

import torch

if __package__:
    from . import synthetic as data
else:
    import synthetic as data


class SyntheticTests(unittest.TestCase):
    def test_replay(self):
        for task in data.CLASSES:
            for n in data.LENGTHS:
                with self.subTest(task=task, n=n):
                    gen = torch.Generator().manual_seed(7)
                    state = gen.get_state()
                    x, y = data.batch(task, 13, n, gen, "cpu")
                    self.assertEqual(x.shape, (13, n))
                    self.assertEqual(y.shape, (13,))
                    self.assertEqual(x.dtype, torch.long)
                    self.assertEqual(y.dtype, torch.long)
                    self.assertTrue(((x >= 0) & (x < data.VOCAB)).all())
                    self.assertTrue(((y >= 0) & (y < data.CLASSES[task])).all())
                    self.assertFalse(torch.equal(x, data.batch(task, 13, n, gen, "cpu")[0]))
                    gen.set_state(state)
                    repeat = data.batch(task, 13, n, gen, "cpu")
                    torch.testing.assert_close(repeat, (x, y))

    def test_recall(self):
        gen = torch.Generator().manual_seed(4)
        for n in data.LENGTHS:
            x, y = data.batch("recall", 17, n, gen, "cpu")
            self.assertTrue((x[:, 0::4] == data.OPEN).all())
            self.assertTrue((x[:, 3:-1:4] == data.CLOSE).all())
            for row, label in zip(x.tolist(), y.tolist(), strict=True):
                keys = row[1::4]
                values = [token-data.VALUE for token in row[2::4]]
                self.assertEqual(len(set(keys)), n//4)
                self.assertTrue(all(0 <= k < data.N_KEYS for k in keys))
                self.assertEqual(sorted(values), sorted(list(range(16)) * (n//64)))
                lookup = dict(zip(keys, values, strict=True))
                self.assertEqual(label, lookup[row[-1]])

    def test_count(self):
        gen = torch.Generator().manual_seed(1)
        for n in data.LENGTHS:
            x, y = data.batch("count", 97, n, gen, "cpu")
            self.assertEqual(y.unique().numel(), 8)
            self.assertTrue((x[:, 1:-1:2] == data.CLOSE).all())
            self.assertTrue((x[:, -1] == data.COUNT).all())
            bits = x[:, 0::2]
            self.assertTrue(((bits == data.MARKED) | (bits == data.UNMARKED)).all())
            total = (bits == data.MARKED).sum(1)
            torch.testing.assert_close(16 * total, (n//2) * (2*y+1))

    def test_invalid_arguments(self):
        for task, size, n in (("invalid", 8, 64), ("count", 0, 64), ("recall", 4, 96)):
            with self.assertRaises(ValueError):
                data.batch(task, size, n, torch.Generator(), "cpu")


if __name__ == "__main__":
    unittest.main()
