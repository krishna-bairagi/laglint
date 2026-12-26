"""Fixpoint Zeller ddmin minimizer, series-length minimizer & standalone `python3 -I -S -O` replay emitter.

Hardened guarantees:
  - Strict boolean predicate validation (rejects truthy `float("nan")`!).
  - Exact integer preservation in standalone replay scripts (`2**53` vs `2**53 + 1` never coerced to float!).
  - Safe emission of `float("nan")`, `float("inf")`, `float("-inf")` literals (zero `NameError`).
  - Validates `len(values) >= window`, per-metric minimum window (`var >= 2`, `skew >= 3`), and finite tolerances.
  - Dimensionless rational skewness ratio in emitted replay script (immune to 1e±120 overflow/underflow).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from laglint.types import is_strict_int, validate_tolerance


@dataclass(frozen=True)
class MinimizedWitness:
    """Result of Zeller ddmin sequence/batch minimization."""

    original_size: int
    minimal_indices: tuple[int, ...]
    oracle_calls: int
    reproduced: bool
    is_1_minimal: bool
    constrained_by_min_size: bool = False


@dataclass(frozen=True)
class MinimizedLength:
    """Result of series-length minimization."""

    original_length: int
    minimal_length: int
    oracle_calls: int
    reproduced: bool
    minimum_proven: bool


def _strict_bool(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    raise TypeError(f"Failure predicate must return a bool, got {type(val).__name__}: {val!r}")


def ddmin_indices(
    n_items: int,
    fails: Callable[[list[int]], bool],
    *,
    min_size: int = 1,
) -> MinimizedWitness:
    """Classic Zeller ddmin with strict progress & fixpoint 1-minimality verification."""
    if not is_strict_int(n_items) or int(n_items) < 0:
        raise ValueError(f"n_items must be an int >= 0, got {n_items!r}")
    if not is_strict_int(min_size) or int(min_size) < 0:
        raise ValueError(f"min_size must be an int >= 0, got {min_size!r}")
    n_tot = int(n_items)
    m_min = int(min_size)
    if n_tot < m_min:
        raise ValueError(f"n_items ({n_tot}) must be >= min_size ({m_min})")

    cache: dict[tuple[int, ...], bool] = {}
    calls = 0

    def test(subset: list[int]) -> bool:
        nonlocal calls
        if len(subset) < m_min:
            return False
        key = tuple(subset)
        if key in cache:
            return cache[key]
        calls += 1
        res = _strict_bool(fails(list(key)))
        cache[key] = res
        return res

    current = list(range(n_tot))
    if not test(current):
        return MinimizedWitness(n_tot, (), calls, reproduced=False, is_1_minimal=False)

    if m_min == 0 and len(current) > 0 and test([]):
        return MinimizedWitness(n_tot, (), calls, reproduced=True, is_1_minimal=True)

    n = 2
    while len(current) > m_min:
        chunk_size = (len(current) + n - 1) // n
        subsets = [current[i : i + chunk_size] for i in range(0, len(current), chunk_size)]
        reduced = False

        for sub in subsets:
            if m_min <= len(sub) < len(current) and test(sub):
                current = sub
                n = 2
                reduced = True
                break
        if reduced:
            continue

        for i in range(len(subsets)):
            comp = [x for j, s in enumerate(subsets) if j != i for x in s]
            if m_min <= len(comp) < len(current) and test(comp):
                current = comp
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue

        if n >= len(current):
            break
        n = min(len(current), n * 2)

    changed = True
    while changed and len(current) > m_min:
        changed = False
        for idx in range(len(current)):
            cand = current[:idx] + current[idx + 1 :]
            if test(cand):
                current = cand
                changed = True
                break

    constrained = len(current) == m_min and m_min > 0
    is_1_min = not constrained
    if not constrained and len(current) > m_min:
        for idx in range(len(current)):
            if test(current[:idx] + current[idx + 1 :]):
                is_1_min = False
                break

    return MinimizedWitness(
        original_size=n_tot,
        minimal_indices=tuple(current),
        oracle_calls=calls,
        reproduced=True,
        is_1_minimal=is_1_min,
        constrained_by_min_size=constrained,
    )


def minimize_series_length(
    initial_length: int,
    fails: Callable[[int], bool],
    *,
    min_length: int = 2,
    mode: Literal["monotonic", "exact"] = "monotonic",
) -> MinimizedLength:
    """Find shortest failing time-series length in `[min_length, initial_length]`."""
    if not is_strict_int(initial_length) or not is_strict_int(min_length):
        raise ValueError("initial_length and min_length must be integers")
    init_n = int(initial_length)
    min_n = int(min_length)
    if init_n < min_n or min_n < 0:
        raise ValueError(f"Require 0 <= min_length ({min_n}) <= initial_length ({init_n})")
    if mode not in ("monotonic", "exact"):
        raise ValueError(f"mode must be 'monotonic' or 'exact', got {mode!r}")

    calls = 0
    cache: dict[int, bool] = {}

    def check(n: int) -> bool:
        nonlocal calls
        if n < min_n:
            return False
        if n in cache:
            return cache[n]
        calls += 1
        res = _strict_bool(fails(n))
        cache[n] = res
        return res

    if not check(init_n):
        if mode == "exact":
            for n in range(min_n, init_n):
                if check(n):
                    return MinimizedLength(init_n, n, calls, reproduced=True, minimum_proven=True)
        return MinimizedLength(init_n, init_n, calls, reproduced=False, minimum_proven=False)

    best = init_n
    lo, hi = min_n, best
    while lo < hi:
        mid = (lo + hi) // 2
        if check(mid):
            hi = mid
            best = mid
        else:
            lo = mid + 1
    while best > min_n and check(best - 1):
        best -= 1

    if mode == "exact":
        for n in range(min_n, best):
            if check(n):
                best = n
                break
        return MinimizedLength(init_n, best, calls, reproduced=True, minimum_proven=True)

    return MinimizedLength(init_n, best, calls, reproduced=True, minimum_proven=(best == min_n))


def _float_expr(val: float) -> str:
    if math.isnan(val):
        return 'float("nan")'
    if math.isinf(val):
        return 'float("inf")' if val > 0 else 'float("-inf")'
    return repr(val)


def _serialize_exact_values(values: Sequence[Any]) -> str:
    parts: list[str] = []
    for v in values:
        if isinstance(v, (bool, np.bool_)):
            raise ValueError("values cannot contain booleans")
        if isinstance(v, (int, np.integer, numbers.Integral)):
            parts.append(repr(int(v)))
        elif isinstance(v, (float, np.floating, numbers.Real)):
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Replay input values must be finite, got {v!r}")
            parts.append(repr(fv))
        else:
            raise ValueError(f"Unsupported value in replay: {v!r}")
    return "[" + ", ".join(parts) + "]"


def emit_standalone_reproducer(
    *,
    title: str,
    check_id: str,
    values: Sequence[int | float],
    window: int,
    observed_value: float,
    metric: Literal["var", "mean", "skew"] = "var",
    ddof: int = 1,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> str:
    """Emit a zero-dependency `python3 -I -S -O` evidence replay script using exact `fractions.Fraction`.

    Preserves exact integers (including > 2^53), safely emits `float("nan")`/`float("inf")`
    for observed non-finite evidence, and uses overflow-safe dimensionless rational ratios.
    """
    if metric not in ("var", "mean", "skew"):
        raise ValueError(f"metric must be 'var', 'mean', or 'skew', got {metric!r}")
    if not is_strict_int(window) or int(window) < 1:
        raise ValueError(f"window must be an int >= 1, got {window!r}")
    w = int(window)
    if metric == "var" and w < 2:
        raise ValueError("window must be >= 2 for sample variance replay")
    if metric == "skew" and w < 3:
        raise ValueError("window must be >= 3 for adjusted skewness replay")
    if not is_strict_int(ddof) or int(ddof) < 0 or int(ddof) >= w:
        raise ValueError(f"ddof ({ddof!r}) must satisfy 0 <= ddof < window ({w})")
    if len(values) < w:
        raise ValueError(f"len(values) ({len(values)}) must be >= window ({w})")

    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    if isinstance(observed_value, (bool, np.bool_)) or not isinstance(
        observed_value, (int, float, np.integer, np.floating, numbers.Real)
    ):
        raise ValueError(f"observed_value must be real numeric, got {observed_value!r}")

    vals_literal = _serialize_exact_values(values)
    obs_expr = _float_expr(float(observed_value))

    return f'''#!/usr/bin/env python3
"""Standalone laglint rational evidence replay (pure stdlib; safe under `python3 -I -S -O`)."""

from fractions import Fraction
import math
import sys

TITLE = {title!r}
CHECK_ID = {check_id!r}
VALUES = {vals_literal}
WINDOW = {w}
DDOF = {int(ddof)}
METRIC = {metric!r}
OBSERVED_VALUE = {obs_expr}
ATOL = {atol_v!r}
RTOL = {rtol_v!r}


def exact_final_window_metric():
    seg = [Fraction(v) for v in VALUES[-WINDOW:]]
    n = len(seg)
    mu = sum(seg, Fraction(0)) / n
    if METRIC == "mean":
        return float(mu)
    deltas = [x - mu for x in seg]
    if METRIC == "var":
        return float(sum((d * d for d in deltas), Fraction(0)) / (n - DDOF))
    m2 = sum((d * d for d in deltas), Fraction(0)) / n
    m3 = sum((d * d * d for d in deltas), Fraction(0)) / n
    if m2 == 0 or m3 == 0:
        return 0.0
    ratio_sq = (m3 * m3) / (m2 * m2 * m2)
    g1 = math.sqrt(float(ratio_sq))
    if m3 < 0:
        g1 = -g1
    adj = math.sqrt(n * (n - 1)) / (n - 2)
    return adj * g1


def main():
    expected = exact_final_window_metric()
    if not (math.isfinite(OBSERVED_VALUE) and math.isfinite(expected)):
        diff = float("inf")
        ok = False
    else:
        diff = abs(OBSERVED_VALUE - expected)
        bound = ATOL + RTOL * abs(expected)
        ok = diff <= bound
    print("laglint evidence replay:", CHECK_ID, "-", TITLE)
    print("  window =", WINDOW, "metric =", METRIC, "tail =", VALUES[-WINDOW:])
    print("  recomputed_exact =", expected, "observed =", OBSERVED_VALUE, "abs_diff =", diff)
    if not ok:
        print("STATUS: FALSIFIED (observed rolling metric disagrees with exact rational oracle)")
        return 1
    print("STATUS: PROVEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
