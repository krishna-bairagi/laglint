"""Law 2: Finite-Window Eviction Memorylessness & Exact Unbounded-Rational Rolling Moments.

Hardened guarantees:
  - Preserves exact precision for both Python `int` AND `np.integer` (e.g. `2**53` vs `2**53 + 1`).
  - Rejects `bool`, `np.bool_`, complex numbers, strings, and non-scalar elements up front.
  - Dimensionless rational ratios for skewness & correlation prevent overflow at `1e120`
    and underflow/ZeroDivisionError at `1e-120`!
  - Exact rational `Fraction` comparison for `mean`/`var`/`rank_pct` catches float64 underflow
    (`var([0, 1e-200]) > 0` vs observed `0.0`).
  - Bidirectional definedness enforcement: unexpected finite values in warmup OR zero-variance
    undefined correlation positions fail loudly.
  - Strictly hard bounds (`abs(r) <= 1.0`, `0 < rank_pct <= 1.0`, `var >= 0.0`, no vacuous all-NaN PROVEN).
  - Immediate snapshot of clean output before poison call in `verify_window_eviction` (immune to reused buffers),
    plus elementwise multi-channel tolerance and non-zero `evicted_magnitude` requirement!
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from laglint.types import (
    CheckResult,
    FindingKind,
    Severity,
    Verdict,
    extract_real_array,
    is_strict_int,
    safe_elements_close,
    validate_tolerance,
)


def _to_exact_fractions(values: Sequence[Any] | NDArray[Any]) -> list[Fraction]:
    """Convert 1D real numeric inputs to exact `Fraction` without losing `np.int64` precision."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"Exact rolling oracle expects 1D input, got shape {values.shape}")
        if np.iscomplexobj(values) or values.dtype.kind not in "iuf":
            raise ValueError(f"Exact rolling oracle requires real numeric inputs (not {values.dtype})")
        raw_items: list[Any] = list(values)
    else:
        raw_items = list(values)

    out: list[Fraction] = []
    for v in raw_items:
        if isinstance(v, (bool, np.bool_)):
            raise ValueError("Boolean values are not valid numeric time-series observations")
        if isinstance(v, (complex, np.complexfloating, str, bytes)):
            raise ValueError(f"Unsupported non-real observation {v!r}")
        if isinstance(v, (int, np.integer, numbers.Integral)):
            out.append(Fraction(int(v)))
        elif isinstance(v, (float, np.floating, numbers.Real)):
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Exact rational rolling oracle requires finite inputs, got {v!r}")
            out.append(Fraction(fv))
        else:
            raise ValueError(f"Unsupported observation type {type(v).__name__}: {v!r}")
    return out


def _window_slice(n: int, t: int, window: int, center: bool) -> tuple[int, int]:
    if not center:
        return max(0, t - window + 1), t + 1
    half_left = window // 2
    half_right = window - half_left
    return max(0, t - half_left), min(n, t + half_right)


def exact_rolling_mean_rational(
    values: Sequence[Any] | NDArray[Any],
    window: int,
    *,
    min_periods: int | None = None,
) -> list[Fraction | None]:
    """Exact sliding arithmetic mean over `window`."""
    if not is_strict_int(window) or int(window) < 1:
        raise ValueError(f"window must be an int >= 1, got {window!r}")
    w = int(window)
    mp = w if min_periods is None else int(min_periods)
    if not is_strict_int(mp) or mp < 1 or mp > w:
        raise ValueError(f"min_periods ({min_periods!r}) must satisfy 1 <= min_periods <= window ({w})")
    xs = _to_exact_fractions(values)
    out: list[Fraction | None] = []
    for t in range(len(xs)):
        lo, hi = _window_slice(len(xs), t, w, center=False)
        seg = xs[lo:hi]
        if len(seg) < mp:
            out.append(None)
        else:
            out.append(sum(seg, Fraction(0)) / len(seg))
    return out


def exact_rolling_var_rational(
    values: Sequence[Any] | NDArray[Any],
    window: int,
    *,
    ddof: int = 1,
    min_periods: int | None = None,
) -> list[Fraction | None]:
    """Exact rational sliding variance `sum((x_i - mean)^2) / (k - ddof)` (zero cancellation!)."""
    if not is_strict_int(window) or int(window) < 1:
        raise ValueError(f"window must be an int >= 1, got {window!r}")
    w = int(window)
    if not is_strict_int(ddof) or int(ddof) < 0 or int(ddof) >= w:
        raise ValueError(f"ddof ({ddof!r}) must satisfy 0 <= ddof < window ({w})")
    d = int(ddof)
    mp = w if min_periods is None else int(min_periods)
    if not is_strict_int(mp) or mp <= d or mp > w:
        raise ValueError(f"min_periods ({min_periods!r}) must satisfy ddof < min_periods <= window ({w})")
    xs = _to_exact_fractions(values)
    out: list[Fraction | None] = []
    for t in range(len(xs)):
        lo, hi = _window_slice(len(xs), t, w, center=False)
        seg = xs[lo:hi]
        if len(seg) < mp:
            out.append(None)
        else:
            k = len(seg)
            mu = sum(seg, Fraction(0)) / k
            s2 = sum(((x - mu) * (x - mu) for x in seg), Fraction(0))
            out.append(s2 / (k - d))
    return out


def exact_rolling_skew_float(
    values: Sequence[Any] | NDArray[Any],
    window: int,
    *,
    constant_is_zero: bool = True,
) -> list[float]:
    """Adjusted Fisher-Pearson sample skewness via dimensionless rational ratio (immune to 1e±120 overflow/underflow!)."""
    if not is_strict_int(window) or int(window) < 3:
        raise ValueError(f"window must be an int >= 3 for sample skewness, got {window!r}")
    n = int(window)
    xs = _to_exact_fractions(values)
    adj = math.sqrt(n * (n - 1)) / (n - 2)
    out: list[float] = []
    for t in range(len(xs)):
        if t + 1 < n:
            out.append(float("nan"))
            continue
        seg = xs[t - n + 1 : t + 1]
        mu = sum(seg, Fraction(0)) / n
        deltas = [x - mu for x in seg]
        m2 = sum((d * d for d in deltas), Fraction(0)) / n
        if m2 == 0:
            out.append(0.0 if constant_is_zero else float("nan"))
            continue
        m3 = sum((d * d * d for d in deltas), Fraction(0)) / n
        if m3 == 0:
            out.append(0.0)
            continue
        # Dimensionless ratio m3^2 / m2^3 is strictly bounded by n (never overflows or underflows!)
        ratio_sq = (m3 * m3) / (m2 * m2 * m2)
        g1 = math.sqrt(float(ratio_sq))
        if m3 < 0:
            g1 = -g1
        out.append(adj * g1)
    return out


def exact_rolling_corr_float(
    x_values: Sequence[Any] | NDArray[Any],
    y_values: Sequence[Any] | NDArray[Any],
    window: int,
) -> list[float]:
    """Exact Pearson rolling correlation via bounded dimensionless rational ratio `sxy^2 / (sxx * syy)`."""
    if not is_strict_int(window) or int(window) < 2:
        raise ValueError(f"window must be an int >= 2 for correlation, got {window!r}")
    w = int(window)
    xs = _to_exact_fractions(x_values)
    ys = _to_exact_fractions(y_values)
    if len(xs) != len(ys):
        raise ValueError(f"x and y must have equal length ({len(xs)} != {len(ys)})")
    out: list[float] = []
    for t in range(len(xs)):
        if t + 1 < w:
            out.append(float("nan"))
            continue
        sx = xs[t - w + 1 : t + 1]
        sy = ys[t - w + 1 : t + 1]
        mx = sum(sx, Fraction(0)) / w
        my = sum(sy, Fraction(0)) / w
        dx = [v - mx for v in sx]
        dy = [v - my for v in sy]
        sxx = sum((v * v for v in dx), Fraction(0))
        syy = sum((v * v for v in dy), Fraction(0))
        if sxx == 0 or syy == 0:
            out.append(float("nan"))
            continue
        sxy = sum((a * b for a, b in zip(dx, dy, strict=True)), Fraction(0))
        if sxy == 0:
            out.append(0.0)
            continue
        # Bounded exact rational r^2 in (0, 1] — immune to 1e±100 overflow/underflow!
        r_sq = (sxy * sxy) / (sxx * syy)
        if r_sq == 1:
            out.append(1.0 if sxy > 0 else -1.0)
        else:
            mag = math.sqrt(float(r_sq))
            out.append(-mag if sxy < 0 else mag)
    return out


def exact_rolling_rank_pct_rational(
    values: Sequence[Any] | NDArray[Any],
    window: int,
    *,
    min_periods: int | None = None,
    center: bool = False,
) -> list[Fraction | None]:
    """Exact rolling percentile rank of `x_t` inside its trailing or centered window, strictly in `(0, 1]`."""
    if not is_strict_int(window) or int(window) < 1:
        raise ValueError(f"window must be an int >= 1, got {window!r}")
    w = int(window)
    mp = w if min_periods is None else int(min_periods)
    if not is_strict_int(mp) or mp < 1 or mp > w:
        raise ValueError(f"min_periods ({min_periods!r}) must satisfy 1 <= min_periods <= window ({w})")
    xs = _to_exact_fractions(values)
    out: list[Fraction | None] = []
    for t in range(len(xs)):
        lo, hi = _window_slice(len(xs), t, w, center=center)
        seg = xs[lo:hi]
        if len(seg) < mp:
            out.append(None)
            continue
        cur = xs[t]
        less = sum(1 for v in seg if v < cur)
        equal = sum(1 for v in seg if v == cur)
        avg_rank = Fraction(2 * less + equal + 1, 2)
        out.append(avg_rank / len(seg))
    return out


def verify_window_eviction(
    rolling_fn: Callable[[NDArray[np.float64]], NDArray[Any]],
    window: int,
    *,
    evicted_magnitude: float = 1e9,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> CheckResult:
    """Prove finite-window eviction memorylessness: expired observations `< t - W + 1` have zero effect.

    Immediately snapshots the clean output before invoking the poisoned input (immune to shared
    mutable output buffers) and checks elementwise bounds across all output channels.
    """
    if not is_strict_int(window) or int(window) < 1:
        raise ValueError(f"window must be an int >= 1, got {window!r}")
    w = int(window)
    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    if isinstance(evicted_magnitude, (bool, np.bool_)) or not isinstance(
        evicted_magnitude, (int, float, np.integer, np.floating, numbers.Real)
    ):
        raise ValueError(f"evicted_magnitude must be real numeric, got {evicted_magnitude!r}")
    ev_mag = float(evicted_magnitude)
    if not math.isfinite(ev_mag) or ev_mag == 0.0:
        raise ValueError(f"evicted_magnitude must be finite and non-zero, got {evicted_magnitude!r}")

    check_id = "LL_WINDOW_EVICTION"
    name = "Finite-Window Eviction Memorylessness"

    tail = np.arange(1, w + 1, dtype=np.float64)
    clean_seq = np.concatenate([[0.0], tail])
    poison_seq = np.concatenate([[ev_mag], tail])

    # Snapshot clean output BEFORE invoking poison call (prevents shared-buffer aliasing!)
    out_clean, err = extract_real_array(rolling_fn(clean_seq.copy()), check_id=check_id, name=name, label="clean")
    if err is not None or out_clean is None:
        return err  # type: ignore[return-value]
    out_poison, err = extract_real_array(rolling_fn(poison_seq.copy()), check_id=check_id, name=name, label="poisoned")
    if err is not None or out_poison is None:
        return err  # type: ignore[return-value]

    if out_clean.ndim < 1 or out_clean.shape != out_poison.shape or out_clean.shape[0] != clean_seq.size:
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.CONTRACT_BREACH,
            kind=FindingKind.CONTRACT_BREACH,
            severity=Severity.HIGH,
            summary=f"Unexpected output shapes: clean={out_clean.shape}, poisoned={out_poison.shape} (expected len {clean_seq.size}).",
        )

    vc = np.asarray(out_clean[-1], dtype=np.float64)
    vp = np.asarray(out_poison[-1], dtype=np.float64)
    if vc.size == 0 or vp.size == 0:
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.LOW,
            summary="Final active window slice is empty.",
        )

    if np.all(np.isnan(vc)) and np.all(np.isnan(vp)):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.LOW,
            summary=f"Both clean and poisoned outputs are NaN at t={w} (cannot verify eviction).",
        )

    if not (np.all(np.isfinite(vc)) and np.all(np.isfinite(vp))):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.FALSIFIED,
            kind=FindingKind.DEFECT,
            severity=Severity.CRITICAL,
            summary=f"Evicted outlier ({ev_mag:.1e}) produced non-finite value at active window step t={w}.",
            metrics={"window": w, "evicted_magnitude": ev_mag},
        )

    ok, raw_diff = safe_elements_close(vc, vp, atol=atol_v, rtol=rtol_v)
    if not bool(np.all(ok)):
        bad_flat = int(np.flatnonzero(~ok)[0])
        c_val = float(vc.reshape(-1)[bad_flat])
        p_val = float(vp.reshape(-1)[bad_flat])
        d_val = float(raw_diff.reshape(-1)[bad_flat])
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.FALSIFIED,
            kind=FindingKind.DEFECT,
            severity=Severity.CRITICAL,
            summary=(
                f"EVICTION CONTAMINATION: expired outlier {ev_mag:.1e} at t=0 corrupted "
                f"window [1..{w}] at t={w} coord={bad_flat} (clean={c_val:.6g} vs poisoned={p_val:.6g}, "
                f"diff={d_val:.6g})."
            ),
            metrics={
                "window": w,
                "evicted_magnitude": ev_mag,
                "bad_coord": bad_flat,
                "clean_value": c_val,
                "poisoned_value": p_val,
                "abs_diff": d_val,
            },
            remediation="Recompute window moments cleanly or use Kahan/Welford eviction resets instead of naive sliding subtraction.",
        )

    max_d = float(np.max(raw_diff))
    return CheckResult(
        check_id=check_id,
        name=name,
        verdict=Verdict.PROVEN,
        kind=FindingKind.CLEAN,
        severity=Severity.INFO,
        summary=f"Window (W={w}) cleanly evicted {ev_mag:.1e} outlier across all channels (max_diff={max_d:.2e}).",
        metrics={"window": w, "abs_diff": max_d},
    )


def verify_rolling_moments(
    observed: NDArray[Any],
    values: Sequence[Any] | NDArray[Any],
    window: int,
    *,
    metric: str = "var",
    y_values: Sequence[Any] | NDArray[Any] | None = None,
    ddof: int = 1,
    min_periods: int | None = None,
    center: bool = False,
    constant_skew_is_zero: bool = True,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> list[CheckResult]:
    """Verify observed rolling statistics against exact rational oracles + strict mathematical bounds."""
    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    obs_arr, domain_err = extract_real_array(
        observed, check_id="LL_MOMENT_DOMAIN", name="Rolling Moment Real-Numeric Domain", label="observed", allow_bool=False
    )
    if domain_err is not None or obs_arr is None:
        return [domain_err]  # type: ignore[list-item]

    obs = np.asarray(obs_arr, dtype=np.float64)
    n = len(values)
    if obs.ndim != 1 or obs.shape[0] != n:
        return [
            CheckResult(
                check_id="LL_MOMENT_DOMAIN",
                name="Rolling Moment Shape",
                verdict=Verdict.CONTRACT_BREACH,
                kind=FindingKind.CONTRACT_BREACH,
                severity=Severity.HIGH,
                summary=f"Expected 1D rolling output of length {n}, got shape {obs.shape}.",
            )
        ]

    # Build exact rational or float reference (`None` means warmup or mathematically undefined -> obs MUST be NaN!)
    ref_rat: list[Fraction | None] | None = None
    ref_flt: list[float] | None = None
    if metric == "mean":
        ref_rat = exact_rolling_mean_rational(values, window, min_periods=min_periods)
    elif metric == "var":
        ref_rat = exact_rolling_var_rational(values, window, ddof=ddof, min_periods=min_periods)
    elif metric == "rank_pct":
        ref_rat = exact_rolling_rank_pct_rational(values, window, min_periods=min_periods, center=center)
    elif metric == "skew":
        ref_flt = exact_rolling_skew_float(values, window, constant_is_zero=constant_skew_is_zero)
    elif metric == "corr":
        rhs = values if y_values is None else y_values
        ref_flt = exact_rolling_corr_float(values, rhs, window)
    else:
        raise ValueError(f"Unsupported rolling metric: {metric!r}")

    results: list[CheckResult] = []
    finite_obs_idx = np.flatnonzero(np.isfinite(obs))

    # 1. Strict hard mathematical range bounds (never vacuous PROVEN on 0 finite entries!)
    domain_violation: str | None = None
    if np.any(np.isinf(obs)):
        idx = int(np.flatnonzero(np.isinf(obs))[0])
        domain_violation = f"Rolling {metric} produced non-finite Inf at index {idx}."
    elif finite_obs_idx.size == 0:
        results.append(
            CheckResult(
                check_id="LL_MOMENT_BOUNDS",
                name=f"Rolling {metric} Mathematical Bounds",
                verdict=Verdict.UNKNOWN,
                kind=FindingKind.DOC_AMBIGUOUS,
                severity=Severity.LOW,
                summary=f"Zero finite rolling {metric} outputs present; cannot prove bounds.",
                metrics={"metric": metric, "finite_count": 0},
            )
        )
    else:
        if metric == "var" and float(np.min(obs[finite_obs_idx])) < 0.0:
            idx = int(finite_obs_idx[int(np.argmin(obs[finite_obs_idx]))])
            domain_violation = f"Rolling variance is negative ({obs[idx]:.6g} < 0) at index {idx}."
        elif metric == "corr":
            max_abs_r = float(np.max(np.abs(obs[finite_obs_idx])))
            if max_abs_r > 1.0:
                idx = int(finite_obs_idx[int(np.argmax(np.abs(obs[finite_obs_idx])))])
                domain_violation = (
                    f"Cauchy-Schwarz VIOLATED: rolling correlation = {obs[idx]:.12g} outside [-1, 1] at index {idx}."
                )
        elif metric == "rank_pct":
            lo_p = float(np.min(obs[finite_obs_idx]))
            hi_p = float(np.max(obs[finite_obs_idx]))
            if lo_p <= 0.0 or hi_p > 1.0:
                bad_idx = int(
                    finite_obs_idx[int(np.argmax(obs[finite_obs_idx])) if hi_p > 1.0 else int(np.argmin(obs[finite_obs_idx]))]
                )
                domain_violation = (
                    f"Probability bound VIOLATED: rolling percentile rank = {obs[bad_idx]:.6g} outside (0, 1] at index {bad_idx}."
                )
        elif metric == "skew":
            # Exact finite-sample upper bound on adjusted Fisher-Pearson skewness: |G1| <= sqrt(n*(n-1))/(n-2) * (n-2)/sqrt(n-1) = sqrt(n)
            skew_bound = math.sqrt(float(window)) + 1e-9
            max_abs_s = float(np.max(np.abs(obs[finite_obs_idx])))
            if max_abs_s > skew_bound:
                idx = int(finite_obs_idx[int(np.argmax(np.abs(obs[finite_obs_idx])))])
                domain_violation = (
                    f"Finite-sample skewness bound VIOLATED: |G1| = {abs(obs[idx]):.6g} > sqrt({window})={math.sqrt(window):.4g} at index {idx}."
                )

        if domain_violation is not None:
            results.append(
                CheckResult(
                    check_id="LL_MOMENT_BOUNDS",
                    name=f"Rolling {metric} Mathematical Bounds",
                    verdict=Verdict.FALSIFIED,
                    kind=FindingKind.DEFECT,
                    severity=Severity.CRITICAL,
                    summary=domain_violation,
                    metrics={"metric": metric, "window": window},
                    remediation=f"Enforce exact mathematical invariants for rolling {metric}.",
                )
            )
        else:
            results.append(
                CheckResult(
                    check_id="LL_MOMENT_BOUNDS",
                    name=f"Rolling {metric} Mathematical Bounds",
                    verdict=Verdict.PROVEN,
                    kind=FindingKind.CLEAN,
                    severity=Severity.INFO,
                    summary=f"All {int(finite_obs_idx.size)} finite rolling {metric} outputs satisfy mathematical bounds.",
                    metrics={"metric": metric, "finite_count": int(finite_obs_idx.size)},
                )
            )

    if domain_violation is not None and finite_obs_idx.size == 0:
        results.append(
            CheckResult(
                check_id="LL_MOMENT_BOUNDS",
                name=f"Rolling {metric} Mathematical Bounds",
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=domain_violation,
                metrics={"metric": metric, "window": window},
            )
        )

    # 2. Exact rational / bidirectional definedness verification
    defined_count = 0
    max_err = 0.0
    atol_q = Fraction(atol_v)
    rtol_q = Fraction(rtol_v)

    for i in range(n):
        if ref_rat is not None:
            expected_q = ref_rat[i]
            is_defined = expected_q is not None
        else:
            assert ref_flt is not None
            expected_f = ref_flt[i]
            is_defined = math.isfinite(expected_f)
            expected_q = None

        oi = float(obs[i])
        if not is_defined:
            # Bidirectional check: warmup and zero-variance undefined positions MUST be NaN!
            if not math.isnan(oi):
                results.append(
                    CheckResult(
                        check_id="LL_MOMENT_EXACT",
                        name=f"Exact Rational Rolling {metric}",
                        verdict=Verdict.FALSIFIED,
                        kind=FindingKind.DEFECT,
                        severity=Severity.HIGH,
                        summary=(
                            f"Rolling {metric} returned finite/inf value {oi:.6g} at index {i} "
                            "where mathematical result is undefined (warmup or zero-variance denominator)."
                        ),
                        metrics={"metric": metric, "first_bad_index": i, "observed": oi},
                    )
                )
                return results
            continue

        defined_count += 1
        if not math.isfinite(oi):
            exp_disp = float(expected_q) if expected_q is not None else expected_f
            results.append(
                CheckResult(
                    check_id="LL_MOMENT_EXACT",
                    name=f"Exact Rational Rolling {metric}",
                    verdict=Verdict.FALSIFIED,
                    kind=FindingKind.DEFECT,
                    severity=Severity.CRITICAL,
                    summary=f"Observed rolling {metric} is non-finite ({oi!r}) at index {i} where exact oracle is {exp_disp:.6g}.",
                    metrics={"metric": metric, "first_bad_index": i, "expected": exp_disp},
                )
            )
            return results

        if expected_q is not None:
            # Exact Fraction comparison (catches var([0, 1e-200]) > 0 vs obs=0.0!)
            obs_q = Fraction(oi)
            diff_q = abs(obs_q - expected_q)
            bound_q = atol_q + rtol_q * abs(expected_q)
            err_f = float(diff_q)
            max_err = max(max_err, err_f)
            if diff_q > bound_q:
                results.append(
                    CheckResult(
                        check_id="LL_MOMENT_EXACT",
                        name=f"Exact Rational Rolling {metric}",
                        verdict=Verdict.FALSIFIED,
                        kind=FindingKind.DEFECT,
                        severity=Severity.CRITICAL,
                        summary=(
                            f"Rolling {metric} (W={window}) diverged from exact rational oracle at index {i}: "
                            f"observed={oi:.6g} vs exact={float(expected_q):.6g} (err={err_f:.6g})."
                        ),
                        metrics={
                            "metric": metric,
                            "window": window,
                            "first_bad_index": i,
                            "observed": oi,
                            "expected": float(expected_q),
                            "max_abs_err": err_f,
                        },
                        remediation="Replace unstable sliding-accumulator arithmetic with exact or stable window moments.",
                    )
                )
                return results
        else:
            ok_arr, diff_arr = safe_elements_close(
                np.array([oi], dtype=np.float64),
                np.array([expected_f], dtype=np.float64),
                atol=atol_v,
                rtol=rtol_v,
            )
            err_f = float(diff_arr[0])
            max_err = max(max_err, err_f)
            if not bool(ok_arr[0]):
                results.append(
                    CheckResult(
                        check_id="LL_MOMENT_EXACT",
                        name=f"Exact Rational Rolling {metric}",
                        verdict=Verdict.FALSIFIED,
                        kind=FindingKind.DEFECT,
                        severity=Severity.CRITICAL,
                        summary=(
                            f"Rolling {metric} (W={window}) diverged from exact rational oracle at index {i}: "
                            f"observed={oi:.6g} vs exact={expected_f:.6g} (err={err_f:.6g})."
                        ),
                        metrics={
                            "metric": metric,
                            "window": window,
                            "first_bad_index": i,
                            "observed": oi,
                            "expected": expected_f,
                            "max_abs_err": err_f,
                        },
                        remediation="Replace unstable sliding-accumulator arithmetic with exact or stable window moments.",
                    )
                )
                return results

    if defined_count == 0:
        results.append(
            CheckResult(
                check_id="LL_MOMENT_EXACT",
                name=f"Exact Rational Rolling {metric}",
                verdict=Verdict.UNKNOWN,
                kind=FindingKind.DOC_AMBIGUOUS,
                severity=Severity.LOW,
                summary=f"Series length {n} has zero defined rolling {metric} positions for window={window}.",
            )
        )
        return results

    results.append(
        CheckResult(
            check_id="LL_MOMENT_EXACT",
            name=f"Exact Rational Rolling {metric}",
            verdict=Verdict.PROVEN,
            kind=FindingKind.CLEAN,
            severity=Severity.INFO,
            summary=f"All {defined_count} rolling {metric} positions match exact rational oracle (max_abs_err={max_err:.2e}).",
            metrics={"metric": metric, "defined_count": defined_count, "max_abs_err": max_err},
        )
    )
    return results
