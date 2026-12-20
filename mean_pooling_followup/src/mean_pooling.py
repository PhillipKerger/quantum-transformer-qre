"""Independent, classical verification of the scaled-attention mean surrogate.

This module estimates no cryptographic resources and changes no original QRE code.
All norms are Euclidean/operator norms unless the name explicitly says otherwise.
"""
from __future__ import annotations

import math
import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("logits must be a nonempty finite vector; restrict the mask first")
    e = np.exp(x - np.max(x))
    return e / e.sum()


def tv_from_uniform(logits: np.ndarray) -> float:
    p = softmax(logits)
    return float(0.5 * np.abs(p - 1.0 / p.size).sum())


def range_tv_bound(logit_range: float, support_size: int) -> float:
    """Sharp universal range bound tanh(range/4), with the m=1 exception."""
    if support_size < 1 or logit_range < 0 or not math.isfinite(logit_range):
        raise ValueError("invalid support or range")
    return 0.0 if support_size == 1 else math.tanh(logit_range / 4.0)


def l2_softmax_bound(centered_logit_norm: float, support_size: int) -> float:
    """||softmax(z)-uniform||_2 <= (exp(||Pz||_2)-1)/m.

    Returns the minimum with the maximum possible simplex distance.
    """
    if support_size < 1 or centered_logit_norm < 0 or not math.isfinite(centered_logit_norm):
        raise ValueError("invalid support or norm")
    if support_size == 1:
        return 0.0
    maximum = math.sqrt(1.0 - 1.0 / support_size)
    if centered_logit_norm > 700:
        return maximum
    return min(maximum, math.expm1(centered_logit_norm) / support_size)


def norm_tv_bound(centered_logit_norm: float, support_size: int) -> float:
    return min(1.0 - 1.0 / support_size,
               0.5 * math.sqrt(support_size) * l2_softmax_bound(centered_logit_norm, support_size))


def allowed_indices(n: int, query: int, causal: bool) -> np.ndarray:
    if n < 1 or not 0 <= query < n:
        raise ValueError("invalid query")
    return np.arange(query + 1 if causal else n)


def paper_scale(sequence: np.ndarray, wq: np.ndarray, wk: np.ndarray) -> float:
    """Common alpha_w upper bound, as in the existing QRE contract."""
    alpha_s_sq = float(np.sum(np.asarray(sequence) ** 2))
    alpha_w = max(float(np.linalg.norm(wq, "fro")), float(np.linalg.norm(wk, "fro")))
    alpha0 = alpha_s_sq * alpha_w ** 2
    if alpha0 <= 0:
        raise ValueError("use positive encoding bounds even for zero matrices")
    return alpha0


def attention_row(sequence: np.ndarray, wq: np.ndarray, wk: np.ndarray,
                  wv: np.ndarray, query: int, alpha0: float,
                  causal: bool = False, beta: float = 1.0) -> dict:
    """One row only; never constructs an N-by-N matrix.

    beta multiplies the logits AFTER division by alpha0. Causal support is
    applied before softmax; no masked infinity enters the analytic norms.
    """
    s = np.asarray(sequence, dtype=float)
    if s.ndim != 2 or alpha0 <= 0 or beta < 0:
        raise ValueError("invalid sequence, scale or beta")
    idx = allowed_indices(len(s), query, causal)
    q = s[query] @ wq
    # Associativity: S @ (Wk @ q), avoiding the full K matrix.
    logits = beta * (s[idx] @ (wk @ q)) / alpha0
    p = softmax(logits)
    values = s[idx] @ wv
    mean = values.mean(axis=0)
    y = p @ values
    r = float(np.linalg.norm(logits - logits.mean()))
    logit_range = float(np.ptp(logits))
    norm_wq, norm_wk = np.linalg.norm(wq, 2), np.linalg.norm(wk, 2)
    entry_bound = float(beta * np.linalg.norm(s[query]) * np.linalg.norm(s[idx], axis=1).max()
                        * norm_wq * norm_wk / alpha0)
    factor_tv = range_tv_bound(2 * entry_bound, len(idx))
    # Translation invariant radius bound: ||sum(p-u)(v-c)|| <= 2 R TV.
    radius = float(np.linalg.norm(values - mean, axis=1).max())
    centered_values = values - mean
    spectral_bound = float(np.linalg.norm(centered_values, 2) * l2_softmax_bound(r, len(idx)))
    return {
        "output": y, "mean": mean, "logits": logits, "probabilities": p,
        "values": values, "support_size": len(idx),
        "tv": float(0.5 * np.abs(p - 1 / len(idx)).sum()),
        "centered_logit_norm": r, "logit_range": logit_range,
        "norm_tv_bound": norm_tv_bound(r, len(idx)),
        "range_tv_bound": range_tv_bound(logit_range, len(idx)),
        "factor_tv_bound": factor_tv,
        "abs_output_error": float(np.linalg.norm(y - mean)),
        "radius_output_bound": 2 * radius * range_tv_bound(logit_range, len(idx)),
        "factor_output_bound": 2 * radius * factor_tv,
        "spectral_output_bound": spectral_bound,
    }


def mean_row_from_embeddings(sequence: np.ndarray, wv: np.ndarray,
                             query: int, causal: bool) -> np.ndarray:
    """O(md+d*d_v), without projecting every value row."""
    idx = allowed_indices(len(sequence), query, causal)
    return np.mean(sequence[idx], axis=0) @ wv


def prefix_mean_rows(sequence: np.ndarray, wv: np.ndarray) -> np.ndarray:
    n = len(sequence)
    return (np.cumsum(sequence, axis=0) / np.arange(1, n + 1)[:, None]) @ wv


def unit_centered_layernorm(x: np.ndarray) -> np.ndarray:
    """Paper's idealized scalar gamma=1/sqrt(d), beta=0, no epsilon."""
    centered = np.asarray(x, dtype=float) - np.mean(x)
    norm = np.linalg.norm(centered)
    if norm == 0:
        raise ValueError("zero centered norm: idealized LayerNorm is undefined")
    return centered / norm


def layernorm_certificate(reference: np.ndarray, delta: float) -> dict:
    gamma = float(np.linalg.norm(reference - np.mean(reference)))
    return {"centered_norm": gamma, "nonzero_surrogate_certified": bool(delta < gamma),
            "state_error_bound": min(2.0, 2.0 * delta / gamma) if gamma else 2.0}


def gelu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


def transformer_row(sequence: np.ndarray, wq: np.ndarray, wk: np.ndarray,
                    wv: np.ndarray, m1: np.ndarray, m2: np.ndarray,
                    query: int, alpha0: float, causal: bool = True,
                    use_mean: bool = False) -> dict:
    """Single head, post-LN, no biases: explicit synthetic surrogate audit."""
    attention = attention_row(sequence, wq, wk, wv, query, alpha0, causal)
    g = attention["mean"] if use_mean else attention["output"]
    pre1 = sequence[query] + g
    h = unit_centered_layernorm(pre1)
    ff = gelu(h @ m1) @ m2
    pre2 = h + ff
    return {"output": unit_centered_layernorm(pre2),
            "first_centered_norm": float(np.linalg.norm(pre1 - pre1.mean())),
            "second_centered_norm": float(np.linalg.norm(pre2 - pre2.mean())),
            "attention_error": attention["abs_output_error"]}


def block_error_certificate(reference: dict, m1: np.ndarray, m2: np.ndarray,
                            attention_error: float) -> dict:
    """Sufficient bound for replacing only this block's attention, fixed input.

    |GELU'| <= 1 + 1/sqrt(2*pi*e). It is not an optimal constant.
    The certificate does not establish stability over arbitrary L layers.
    """
    g1, g2 = reference["first_centered_norm"], reference["second_centered_norm"]
    lip_gelu = 1 + 1 / math.sqrt(2 * math.pi * math.e)
    lip_ff_residual = 1 + np.linalg.norm(m1, 2) * np.linalg.norm(m2, 2) * lip_gelu
    if g1 <= 0 or g2 <= 0:
        return {"certified": False, "bound": 2.0}
    first_error = 2 * attention_error / g1
    second_input_error = lip_ff_residual * first_error
    return {"certified": bool(attention_error < g1 and second_input_error < g2),
            "bound": min(2.0, 2 * second_input_error / g2),
            "first_ln_bound": first_error,
            "ff_residual_lipschitz_bound": float(lip_ff_residual)}


def cancellation_example(n: int) -> dict:
    """Legal unit-row example: near-uniform attention, far-apart final states.

    Both Wq,Wk have Frobenius norm 1; Wv has norm <=1. FFN is zero.
    The small centered residual norm intentionally violates good conditioning.
    """
    if n < 4 or n % 2:
        raise ValueError("use an even n >=4")
    v0 = np.ones(3) / math.sqrt(3)
    v1 = np.array([1., -1., 0.]) / math.sqrt(2)
    v2 = np.array([1., 1., -2.]) / math.sqrt(6)
    t, b = 0.25, n ** -3
    a = math.sqrt(1 - t * t)
    signs = np.tile([-1., 1.], n // 2)
    s = a * v0 + signs[:, None] * t * v1
    wq = wk = np.outer(v1, v1)
    wv = np.outer(v0, -t / a * v1 + b / a * v2) + 0.5 * np.outer(v1, v1)
    m1, m2 = np.zeros((3, 3)), np.zeros((3, 3))
    exact = transformer_row(s, wq, wk, wv, m1, m2, n - 1, float(n))
    mean = transformer_row(s, wq, wk, wv, m1, m2, n - 1, float(n), use_mean=True)
    att = attention_row(s, wq, wk, wv, n - 1, float(n), True)
    overlap = float(np.dot(exact["output"], mean["output"]))
    return {"N": n, "tv": att["tv"], "attention_error": att["abs_output_error"],
            "first_centered_norm_exact": exact["first_centered_norm"],
            "first_centered_norm_mean": mean["first_centered_norm"],
            "final_state_l2_error": float(np.linalg.norm(exact["output"] - mean["output"])),
            "final_state_trace_distance": math.sqrt(max(0., 1 - overlap ** 2)),
            "wv_frobenius_norm": float(np.linalg.norm(wv, "fro")),
            "max_row_norm_error": float(np.max(np.abs(np.linalg.norm(s, axis=1) - 1))),
            "certificate": block_error_certificate(exact, m1, m2, att["abs_output_error"])}
