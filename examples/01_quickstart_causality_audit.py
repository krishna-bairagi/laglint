#!/usr/bin/env python3
"""Example 01: Zero-dependency pure-NumPy temporal causality, window eviction & RevIN audit."""

from __future__ import annotations

import numpy as np

import laglint as ll


def main() -> None:
    seq = ll.make_nonstationary_series(20)

    # 1. Prove causal EMA passes fixed-shape noninterference, while shift(-1) fails loudly
    def causal_ema(x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        out[0] = x[0]
        for i in range(1, x.size):
            out[i] = 0.3 * x[i] + 0.7 * out[i - 1]
        return out

    print("Causal EMA:     ", ll.verify_temporal_noninterference(causal_ema, seq, cutoff=10).summary)
    print("Leaky shift(-1):", ll.verify_temporal_noninterference(lambda x: np.roll(x, -1), seq, cutoff=10).summary)

    # 2. Exact rational rolling variance proves var([1e9, 1, 2]) at t=2 is exact 0.5
    exact_vars = ll.exact_rolling_var_rational([10**9, 1, 2], window=2)
    print("Exact Fraction rolling(2).var([1e9, 1, 2]):", exact_vars)

    # 3. IEEE-754 masked-NaN isolation check
    m = np.ones(16, dtype=bool)
    m[0] = False
    leaky = ll.verify_masked_nan_isolation(lambda v, mask: np.array([float(np.sum(v * mask))]), np.ones(16), m)
    print("Leaky NaN*mask: ", leaky.summary)


if __name__ == "__main__":
    main()
