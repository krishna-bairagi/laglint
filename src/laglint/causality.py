"""Law 1: Filtration Causality, Fixed-Shape Temporal Noninterference, Point-in-Time & Entity Isolation.

Hardened guarantees:
  - Rejects empty probe tuples (`future_probes=()`) so arbitrary lookahead can NEVER pass vacuously.
  - Scale-aware, odd/fractional, and seeded-random future perturbations catch parity leaks
    (`x[-1] % 2`), channel-difference leaks, and huge-magnitude absorption (`1e30 + 1000`).
  - Baseline determinism pre-check: stochastic/stateful callables return UNKNOWN (never mislabeled lookahead).
  - Baseline finiteness check: stable non-finite outputs return CONTRACT_BREACH (never mislabeled lookahead).
  - Preserves exact integer outputs (`2^53` vs `2^53 + 1`), checks `ndim >= 1` (no scalar `IndexError`),
    and uses overflow-safe `safe_elements_close` (no `inf <= inf` false proofs at ±1e308!).
  - Entity isolation tests `[A]`, `[A, B]`, `[B, A]`, AND `[A, C]` with `allow_aligned_nan=True`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from laglint.types import (
    AvailabilityRecord,
    CheckResult,
    FindingKind,
    Severity,
    Verdict,
    extract_real_array,
    is_strict_int,
    safe_elements_close,
    validate_tolerance,
)


def make_nonstationary_series(length: int, *, seed: int = 7) -> NDArray[np.float64]:
    """Deterministic non-stationary float64 test series (trend + chirp + impulses)."""
    if not is_strict_int(length) or int(length) < 1:
        raise ValueError(f"length must be an int >= 1, got {length!r}")
    n = int(length)
    t = np.arange(n, dtype=np.float64)
    rng = np.random.default_rng(seed)
    trend = 0.05 * t
    osc = np.sin(0.37 * t + 0.013 * t * t)
    noise = rng.normal(0.0, 0.2, size=n)
    sig = 10.0 + trend + osc + noise
    if n >= 5:
        sig[n // 3] += 3.5
    return np.asarray(sig, dtype=np.float64)


def _compare_prefix_arrays(
    a: NDArray[Any],
    b: NDArray[Any],
    *,
    atol: float,
    rtol: float,
    allow_aligned_nan: bool,
) -> tuple[bool, float, int, str]:
    """Fail-closed overflow-safe comparison of two prefix arrays."""
    if a.shape != b.shape:
        return False, float("inf"), 0, f"shape mismatch {a.shape} vs {b.shape}"

    if a.dtype.kind in ("i", "u") and b.dtype.kind in ("i", "u"):
        ok_arr, raw_diff = safe_elements_close(a, b, atol=atol, rtol=rtol)
        if not bool(np.all(ok_arr)):
            viol = ~ok_arr
            per_t = np.any(viol, axis=tuple(range(1, a.ndim))) if a.ndim > 1 else viol
            first_bad = int(np.flatnonzero(per_t)[0])
            return False, float(np.max(raw_diff)), first_bad, f"prefix diverged at index {first_bad} (max_abs_diff={float(np.max(raw_diff)):.6g})"
        return True, float(np.max(raw_diff)), -1, "ok"

    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    nan_a = np.isnan(af)
    nan_b = np.isnan(bf)
    inf_a = np.isinf(af)
    inf_b = np.isinf(bf)

    if np.any(inf_a) or np.any(inf_b):
        bad = int(np.flatnonzero(np.any(inf_a | inf_b, axis=tuple(range(1, af.ndim))) if af.ndim > 1 else (inf_a | inf_b))[0])
        return False, float("inf"), bad, "non-finite Inf value encountered in prefix"

    if not allow_aligned_nan:
        if np.any(nan_a) or np.any(nan_b):
            bad = int(np.flatnonzero(np.any(nan_a | nan_b, axis=tuple(range(1, af.ndim))) if af.ndim > 1 else (nan_a | nan_b))[0])
            return False, float("nan"), bad, "NaN encountered in prefix"
        finite_mask = np.ones_like(af, dtype=bool)
    else:
        if not np.array_equal(nan_a, nan_b):
            diff_nan = nan_a ^ nan_b
            bad = int(np.flatnonzero(np.any(diff_nan, axis=tuple(range(1, af.ndim))) if af.ndim > 1 else diff_nan)[0])
            return False, float("nan"), bad, f"NaN mask changed at index {bad}"
        finite_mask = ~nan_a

    if not np.any(finite_mask):
        return False, 0.0, -1, "all prefix entries are NaN (vacuous comparison)"

    a_fin = np.where(finite_mask, af, 0.0)
    b_fin = np.where(finite_mask, bf, 0.0)
    ok_arr, raw_diff = safe_elements_close(a_fin, b_fin, atol=atol, rtol=rtol)
    viol = finite_mask & ~ok_arr
    max_d = float(np.max(np.where(finite_mask, raw_diff, 0.0)))
    if np.any(viol):
        per_t = np.any(viol, axis=tuple(range(1, af.ndim))) if af.ndim > 1 else viol
        first_bad = int(np.flatnonzero(per_t)[0])
        return False, max_d, first_bad, f"prefix diverged at time index {first_bad} (max_abs_diff={max_d:.6g})"
    return True, max_d, -1, "ok"


def _perturb_future(x: NDArray[np.float64], cutoff: int, probe_name: str) -> NDArray[np.float64]:
    """Generate a guaranteed-distinct future continuation for `t > cutoff`."""
    xp = x.copy()
    tail = xp[cutoff + 1 :]
    scale = max(float(np.max(np.abs(x))) if x.size else 1.0, 1.0)
    if probe_name == "impulse_next":
        delta = max(1000.0, 0.1 * scale)
        xp[cutoff + 1] = xp[cutoff + 1] + delta
        if np.array_equal(xp[cutoff + 1], x[cutoff + 1]):
            xp[cutoff + 1] = np.nextafter(xp[cutoff + 1], np.inf)
    elif probe_name == "odd_fractional_shift":
        # Guarantees integer parity flip (round(k + 1 + u) == k + 1 for |u| <= 0.35)
        # AND breaks per-position / per-channel equal-shift invariance!
        rng = np.random.default_rng(1337)
        jitter = rng.uniform(-0.35, 0.35, size=tail.shape)
        if scale > 1e14:
            step = np.maximum(1.0, 0.05 * np.abs(tail))
            xp[cutoff + 1 :] = tail + step * (1.0 + jitter)
        else:
            xp[cutoff + 1 :] = tail + 1.0 + jitter
    elif probe_name == "negate_future":
        xp[cutoff + 1 :] = -tail - max(50.3, 0.05 * scale)
    elif probe_name == "seeded_random_suffix":
        rng = np.random.default_rng(9001)
        xp[cutoff + 1 :] = rng.normal(loc=0.0, scale=max(10.0, 0.5 * scale), size=tail.shape)
    else:
        raise ValueError(f"Unknown future probe: {probe_name!r}")
    return xp


def verify_temporal_noninterference(
    feature_fn: Callable[[NDArray[np.float64]], NDArray[Any]],
    series: NDArray[Any],
    cutoff: int,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    allow_aligned_nan: bool = True,
    future_probes: tuple[str, ...] = ("impulse_next", "odd_fractional_shift", "negate_future", "seeded_random_suffix"),
) -> CheckResult:
    """Prove fixed-shape temporal noninterference across tested future continuations."""
    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    if not future_probes:
        raise ValueError("future_probes must be non-empty")

    raw_x = np.asarray(series)
    if np.iscomplexobj(raw_x) or raw_x.dtype.kind not in "iuf":
        raise ValueError(f"series must be real numeric, got dtype={raw_x.dtype}")
    x = np.array(raw_x, dtype=np.float64, copy=True)
    if x.ndim < 1 or x.shape[0] < 2 or x.size == 0:
        raise ValueError(f"series must be non-empty with time length >= 2 along axis 0, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("series must contain only finite inputs")
    if not is_strict_int(cutoff) or not (0 <= int(cutoff) < x.shape[0] - 1):
        raise ValueError(f"cutoff ({cutoff!r}) must satisfy 0 <= cutoff < len(series) - 1 ({x.shape[0] - 1})")
    cut = int(cutoff)

    check_id = "LL_TEMPORAL_NONINTERFERENCE"
    name = "Fixed-Shape Temporal Noninterference"

    base_out, err = extract_real_array(feature_fn(x.copy()), check_id=check_id, name=name, label="baseline")
    if err is not None or base_out is None:
        return err  # type: ignore[return-value]
    if base_out.ndim < 1 or base_out.shape[0] != x.shape[0]:
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.CONTRACT_BREACH,
            kind=FindingKind.CONTRACT_BREACH,
            severity=Severity.HIGH,
            summary=f"Expected output with axis-0 length {x.shape[0]}, got shape {base_out.shape}.",
            metrics={"input_length": x.shape[0], "output_shape": list(base_out.shape)},
        )

    # Check baseline numerical eligibility (stable Inf is a CONTRACT_BREACH, NOT lookahead leakage!)
    base_prefix = base_out[: cut + 1]
    if base_prefix.dtype.kind == "f" and np.any(np.isinf(base_prefix)):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.CONTRACT_BREACH,
            kind=FindingKind.CONTRACT_BREACH,
            severity=Severity.HIGH,
            summary="Baseline prefix already contains non-finite Inf values before any future perturbation.",
        )

    # Determinism pre-check: stochastic or stateful functions return UNKNOWN (not lookahead!)
    base_repeat, err = extract_real_array(feature_fn(x.copy()), check_id=check_id, name=name, label="baseline_repeat")
    if err is not None or base_repeat is None:
        return err  # type: ignore[return-value]
    det_ok, det_diff, _, det_reason = _compare_prefix_arrays(
        base_prefix, base_repeat[: cut + 1], atol=atol_v, rtol=rtol_v, allow_aligned_nan=allow_aligned_nan
    )
    if not det_ok:
        if "vacuous" in det_reason:
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.UNKNOWN,
                kind=FindingKind.DOC_AMBIGUOUS,
                severity=Severity.LOW,
                summary=f"Cannot prove causality at cutoff={cut}: {det_reason}.",
                metrics={"cutoff": cut},
            )
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.MEDIUM,
            summary=f"Feature function is non-deterministic on identical input ({det_reason}); cannot isolate lookahead.",
            metrics={"cutoff": cut, "repeat_diff": det_diff},
        )

    worst_diff = 0.0
    for probe_name in future_probes:
        x_pert = _perturb_future(x, cut, probe_name)
        pert_out, err = extract_real_array(feature_fn(x_pert), check_id=check_id, name=name, label=f"probe({probe_name})")
        if err is not None or pert_out is None:
            return err  # type: ignore[return-value]

        if pert_out.shape != base_out.shape:
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=f"Future perturbation `{probe_name}` changed output shape {base_out.shape} -> {pert_out.shape}.",
            )

        ok, max_d, first_bad, reason = _compare_prefix_arrays(
            base_prefix, pert_out[: cut + 1], atol=atol_v, rtol=rtol_v, allow_aligned_nan=allow_aligned_nan
        )
        if not ok:
            if first_bad == -1 and "vacuous" in reason:
                return CheckResult(
                    check_id=check_id,
                    name=name,
                    verdict=Verdict.UNKNOWN,
                    kind=FindingKind.DOC_AMBIGUOUS,
                    severity=Severity.LOW,
                    summary=f"Cannot prove causality at cutoff={cut}: {reason}.",
                    metrics={"cutoff": cut, "probe": probe_name},
                )
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=f"LOOKAHEAD LEAKAGE detected under `{probe_name}` (perturbing t > {cut}): {reason}.",
                metrics={
                    "cutoff": cut,
                    "failed_probe": probe_name,
                    "first_leaked_index": first_bad,
                    "max_abs_diff": max_d,
                    "prefix_affected_span": cut - first_bad + 1,
                },
                remediation=(
                    "Eliminate future-peeking operators (`center=True`, `.bfill()`, `.shift(-k)`, "
                    "global scalers fit over future rows, or zero-phase filters)."
                ),
            )
        worst_diff = max(worst_diff, max_d)

    return CheckResult(
        check_id=check_id,
        name=name,
        verdict=Verdict.PROVEN,
        kind=FindingKind.CLEAN,
        severity=Severity.INFO,
        summary=(
            f"Prefix [0..{cut}] is invariant across all {len(future_probes)} tested future probes "
            f"(max_abs_diff={worst_diff:.2e}, atol={atol_v:.1e}, rtol={rtol_v:.1e})."
        ),
        metrics={"cutoff": cut, "probes_passed": len(future_probes), "max_abs_diff": worst_diff},
    )


def verify_streaming_truncation_parity(
    feature_fn: Callable[[NDArray[np.float64]], NDArray[Any]],
    series: NDArray[Any],
    cutoff: int,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-6,
    allow_aligned_nan: bool = True,
) -> CheckResult:
    """Verify variable-length prefix parity: F(x[:cutoff+1]) == F(x)[:cutoff+1]."""
    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    raw_x = np.asarray(series)
    if np.iscomplexobj(raw_x) or raw_x.dtype.kind not in "iuf":
        raise ValueError(f"series must be real numeric, got dtype={raw_x.dtype}")
    x = np.array(raw_x, dtype=np.float64, copy=True)
    if x.ndim < 1 or x.shape[0] < 2 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("series must be finite, non-empty, with time length >= 2")
    if not is_strict_int(cutoff) or not (0 <= int(cutoff) < x.shape[0] - 1):
        raise ValueError(f"cutoff ({cutoff!r}) must satisfy 0 <= cutoff < {x.shape[0] - 1}")
    cut = int(cutoff)

    check_id = "LL_STREAMING_TRUNCATION"
    name = "Streaming Prefix-Truncation Parity"

    short_out, err = extract_real_array(feature_fn(x[: cut + 1].copy()), check_id=check_id, name=name, label="truncated")
    if err is not None or short_out is None:
        return err  # type: ignore[return-value]
    full_out, err = extract_real_array(feature_fn(x.copy()), check_id=check_id, name=name, label="full")
    if err is not None or full_out is None:
        return err  # type: ignore[return-value]

    if short_out.ndim < 1 or full_out.ndim < 1 or short_out.shape[0] != cut + 1 or full_out.shape[0] != x.shape[0]:
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.CONTRACT_BREACH,
            kind=FindingKind.CONTRACT_BREACH,
            severity=Severity.HIGH,
            summary=f"Unexpected output shapes: truncated={short_out.shape} (exp len {cut + 1}), full={full_out.shape} (exp len {x.shape[0]}).",
        )

    ok, max_d, first_bad, reason = _compare_prefix_arrays(
        short_out, full_out[: cut + 1], atol=atol_v, rtol=rtol_v, allow_aligned_nan=allow_aligned_nan
    )
    if not ok:
        if first_bad == -1 and "vacuous" in reason:
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.UNKNOWN,
                kind=FindingKind.DOC_AMBIGUOUS,
                severity=Severity.LOW,
                summary=f"Vacuous streaming comparison at cutoff={cut}: {reason}.",
            )
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.FALSIFIED,
            kind=FindingKind.DEFECT,
            severity=Severity.CRITICAL,
            summary=f"Appending {x.shape[0] - cut - 1} future step(s) altered historical prefix [0..{cut}]: {reason}.",
            metrics={
                "cutoff": cut,
                "first_divergent_index": first_bad,
                "max_abs_diff": max_d,
                "full_length": x.shape[0],
            },
            remediation="Ensure feature calculation depends strictly on observations up to t and never on total series length.",
        )

    return CheckResult(
        check_id=check_id,
        name=name,
        verdict=Verdict.PROVEN,
        kind=FindingKind.CLEAN,
        severity=Severity.INFO,
        summary=f"Truncated prefix [0..{cut}] matches full-series prefix (max_abs_diff={max_d:.2e}).",
        metrics={"cutoff": cut, "max_abs_diff": max_d},
    )


def verify_point_in_time_ledger(records: Iterable[AvailabilityRecord]) -> CheckResult:
    """Verify exact point-in-time availability law: `available_time <= prediction_time`."""
    rec_list = list(records)
    check_id = "LL_PIT_AVAILABILITY"
    name = "Point-in-Time Availability Ledger Law"
    if not rec_list:
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.LOW,
            summary="Empty point-in-time ledger; cannot prove availability conformance.",
        )

    violations: list[dict[str, Any]] = []
    future_known_valid = 0
    for idx, rec in enumerate(rec_list):
        rec.validate()
        if rec.available_time > rec.prediction_time:
            violations.append(
                {
                    "record_index": idx,
                    "entity_id": rec.entity_id,
                    "feature_name": rec.feature_name,
                    "available_time": rec.available_time,
                    "prediction_time": rec.prediction_time,
                    "leak_delta": rec.available_time - rec.prediction_time,
                }
            )
        elif rec.event_time > rec.prediction_time:
            future_known_valid += 1

    if violations:
        first = violations[0]
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.FALSIFIED,
            kind=FindingKind.DEFECT,
            severity=Severity.CRITICAL,
            summary=(
                f"{len(violations)}/{len(rec_list)} ledger observation(s) violate point-in-time availability "
                f"(first: entity={first['entity_id']!r}, feature={first['feature_name']!r}, "
                f"available_time={first['available_time']} > prediction_time={first['prediction_time']})."
            ),
            metrics={
                "total_records": len(rec_list),
                "violation_count": len(violations),
                "max_leak_delta": max(v["leak_delta"] for v in violations),
                "first_violation": first,
            },
            remediation="Use backward `as-of` joins keyed on publication/available timestamp (`available_time <= prediction_time`).",
        )

    return CheckResult(
        check_id=check_id,
        name=name,
        verdict=Verdict.PROVEN,
        kind=FindingKind.CLEAN,
        severity=Severity.INFO,
        summary=(
            f"All {len(rec_list)} observations satisfy available_time <= prediction_time "
            f"(including {future_known_valid} valid future-known covariate(s))."
        ),
        metrics={"total_records": len(rec_list), "violation_count": 0, "future_known_valid": future_known_valid},
    )


def verify_entity_isolation(
    batch_fn: Callable[[list[NDArray[np.float64]]], NDArray[Any]],
    series_a: NDArray[Any],
    partner_series: NDArray[Any],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    allow_aligned_nan: bool = True,
) -> CheckResult:
    """Verify entity / cross-batch isolation across solo `[A]`, `[A, B]`, `[B, A]`, and `[A, C]`."""
    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    raw_a = np.asarray(series_a)
    raw_b = np.asarray(partner_series)
    if np.iscomplexobj(raw_a) or np.iscomplexobj(raw_b) or raw_a.dtype.kind not in "iuf" or raw_b.dtype.kind not in "iuf":
        raise ValueError("series_a and partner_series must be real numeric")
    a = np.array(raw_a, dtype=np.float64, copy=True)
    b = np.array(raw_b, dtype=np.float64, copy=True)
    if a.size == 0 or b.size == 0 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("series_a and partner_series must be non-empty and finite")
    c = -2.0 * b + 17.5  # Independent second partner C

    check_id = "LL_ENTITY_ISOLATION"
    name = "Cross-Entity / Cross-Batch Isolation"

    solo, err = extract_real_array(batch_fn([a.copy()]), check_id=check_id, name=name, label="solo([A])")
    if err is not None or solo is None:
        return err  # type: ignore[return-value]
    pair_ab, err = extract_real_array(batch_fn([a.copy(), b.copy()]), check_id=check_id, name=name, label="batch([A, B])")
    if err is not None or pair_ab is None:
        return err  # type: ignore[return-value]
    pair_ba, err = extract_real_array(batch_fn([b.copy(), a.copy()]), check_id=check_id, name=name, label="batch([B, A])")
    if err is not None or pair_ba is None:
        return err  # type: ignore[return-value]
    pair_ac, err = extract_real_array(batch_fn([a.copy(), c.copy()]), check_id=check_id, name=name, label="batch([A, C])")
    if err is not None or pair_ac is None:
        return err  # type: ignore[return-value]

    if (
        solo.ndim < 1 or pair_ab.ndim < 1 or pair_ba.ndim < 1 or pair_ac.ndim < 1
        or solo.shape[0] != 1 or pair_ab.shape[0] != 2 or pair_ba.shape[0] != 2 or pair_ac.shape[0] != 2
    ):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.CONTRACT_BREACH,
            kind=FindingKind.CONTRACT_BREACH,
            severity=Severity.HIGH,
            summary=f"Unexpected batch shapes: solo={solo.shape}, [A,B]={pair_ab.shape}, [B,A]={pair_ba.shape}, [A,C]={pair_ac.shape}.",
        )

    ok_ab, d_ab, bad_ab, reason_ab = _compare_prefix_arrays(solo[0], pair_ab[0], atol=atol_v, rtol=rtol_v, allow_aligned_nan=allow_aligned_nan)
    ok_ba, d_ba, bad_ba, reason_ba = _compare_prefix_arrays(solo[0], pair_ba[1], atol=atol_v, rtol=rtol_v, allow_aligned_nan=allow_aligned_nan)
    ok_ac, d_ac, bad_ac, reason_ac = _compare_prefix_arrays(solo[0], pair_ac[0], atol=atol_v, rtol=rtol_v, allow_aligned_nan=allow_aligned_nan)

    if any("vacuous" in r for r in (reason_ab, reason_ba, reason_ac)):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.LOW,
            summary="All Entity A outputs are NaN (vacuous isolation check).",
        )

    if not (ok_ab and ok_ba and ok_ac):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.FALSIFIED,
            kind=FindingKind.DEFECT,
            severity=Severity.CRITICAL,
            summary=(
                f"Entity A output drifted across batch partners: "
                f"[A,B]->{reason_ab}; [B,A]->{reason_ba}; [A,C]->{reason_ac}."
            ),
            metrics={
                "diff_ab": d_ab,
                "diff_ba": d_ba,
                "diff_ac": d_ac,
                "first_bad_ab": bad_ab,
                "first_bad_ba": bad_ba,
                "first_bad_ac": bad_ac,
            },
            remediation="Compute per-entity statistics, masks, and non-negativity clamps independently per batch item.",
        )

    worst = max(d_ab, d_ba, d_ac)
    return CheckResult(
        check_id=check_id,
        name=name,
        verdict=Verdict.PROVEN,
        kind=FindingKind.CLEAN,
        severity=Severity.INFO,
        summary=f"Entity A is isolated across solo, [A,B], [B,A], and [A,C] batches (max_abs_diff={worst:.2e}).",
        metrics={"diff_ab": d_ab, "diff_ba": d_ba, "diff_ac": d_ac, "max_diff": worst},
    )
