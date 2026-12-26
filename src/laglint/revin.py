"""Law 3: Positive-Affine RevIN Group Equivariance, Masked-NaN Isolation & Patch-Support Cones.

Hardened guarantees:
  - Rejects complex/string/object/empty outputs via shared `extract_real_array`.
  - Overflow-safe `reference_revin_forward` (handles `[1e308, 1e308]` cleanly without inf/NaN!)
    and strictly positive finite `eps` validation.
  - Rejects identity affine transforms (`alpha=1, beta=0`) and unrepresentable expected-value overflow (`UNKNOWN`).
  - Dtype-aware `verify_revin_roundtrip` with span-based offset tolerance (catches `x + 1e-4` bias
    AND supports float32 models without ULP false positives!).
  - Multi-slot asymmetric perturbations in `verify_masked_nan_isolation` (catches `x[0] - x[1]`
    cross-slot cancellation!) and requires finite unmasked observations + >= 1 observed & >= 1 masked slot.
  - Uncovered-index perturbations in `verify_dropped_prefix_isolation` cover prefix, suffix, AND internal
    stride gaps (`patch_stride > patch_length`) with independent per-coordinate probes (catches `x[:1] - x[1:2]`
    and `median(x)` leaks!), plus exact shape equality (no `(1,)` vs `(2,)` broadcasting!).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from laglint.types import (
    CheckResult,
    FindingKind,
    PatchSpec,
    Severity,
    Verdict,
    extract_real_array,
    safe_elements_close,
    validate_tolerance,
)


def _validate_real_mask(mask: Any, expected_shape: tuple[int, ...]) -> NDArray[np.bool_]:
    m = np.asarray(mask)
    if np.iscomplexobj(m) or m.dtype.kind not in "biuf":
        raise ValueError(f"mask must be bool or real numeric in {{0, 1}}, got dtype={m.dtype}")
    if m.shape != expected_shape:
        raise ValueError(f"mask shape {m.shape} != expected shape {expected_shape}")
    if m.dtype.kind == "f" and not np.all(np.isfinite(m)):
        raise ValueError("mask contains non-finite values")
    if m.dtype.kind != "b" and not np.all(np.isin(m, (0, 1))):
        raise ValueError("mask must contain only {0, 1} or bool")
    return np.asarray(m != 0, dtype=np.bool_)


def reference_revin_forward(
    values: NDArray[Any],
    mask: NDArray[Any] | None = None,
    *,
    eps: float = 1e-6,
) -> tuple[NDArray[np.float64], float, float]:
    """Overflow-safe exact masked RevIN forward normalization (immune to masked NaNs & 1e308)."""
    if isinstance(eps, (bool, np.bool_)) or not isinstance(eps, (int, float, np.floating, numbers.Real)):
        raise ValueError(f"eps must be a positive finite float, got {eps!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")

    raw_v = np.asarray(values)
    if np.iscomplexobj(raw_v) or raw_v.dtype.kind not in "iuf":
        raise ValueError(f"values must be real numeric, got dtype={raw_v.dtype}")
    x = np.array(raw_v, dtype=np.float64, copy=True)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("values must be non-empty 1D")

    valid = np.ones(x.shape[0], dtype=bool) if mask is None else _validate_real_mask(mask, x.shape)
    if not np.any(valid):
        raise ValueError("mask has zero observed entries")
    obs = x[valid]
    if not np.all(np.isfinite(obs)):
        raise ValueError("unmasked values contain NaN or Inf")

    # Overflow-safe mean & std via anchor-shifted differences (handles [1e308, 1e308] cleanly!)
    anchor = float(obs[0])
    shifted = obs - anchor
    scale_max = float(np.max(np.abs(shifted)))
    if scale_max == 0.0:
        mu = anchor
        sigma = 0.0
    else:
        scaled = shifted / scale_max
        mu_scaled = float(np.mean(scaled))
        mu = anchor + mu_scaled * scale_max
        if not math.isfinite(mu):
            raise OverflowError("RevIN mean overflowed float64")
        sigma_scaled = float(np.sqrt(np.mean((scaled - mu_scaled) ** 2)))
        sigma = sigma_scaled * scale_max
        if not math.isfinite(sigma):
            raise OverflowError("RevIN standard deviation overflowed float64")

    safe_scale = 1.0 if sigma < eps_f else sigma
    # Sanitize masked slots BEFORE subtracting mu so masked NaN never enters arithmetic
    clean_x = np.where(valid, x, mu)
    normed = np.where(valid, (clean_x - mu) / safe_scale, 0.0)
    return np.asarray(normed, dtype=np.float64), mu, safe_scale


def reference_revin_inverse(
    normed: NDArray[Any],
    mu: float,
    safe_scale: float,
) -> NDArray[np.float64]:
    """Exact symmetric RevIN inverse using the SAME positive finite `safe_scale` used in forward!"""
    raw_z = np.asarray(normed)
    if np.iscomplexobj(raw_z) or raw_z.dtype.kind not in "iuf":
        raise ValueError(f"normed must be real numeric, got dtype={raw_z.dtype}")
    if isinstance(mu, (bool, np.bool_)) or not math.isfinite(float(mu)):
        raise ValueError(f"mu must be finite, got {mu!r}")
    if isinstance(safe_scale, (bool, np.bool_)) or not math.isfinite(float(safe_scale)) or float(safe_scale) <= 0.0:
        raise ValueError(f"safe_scale must be finite and > 0, got {safe_scale!r}")
    z = np.array(raw_z, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(z)):
        raise ValueError("normed contains non-finite values")
    out = z * float(safe_scale) + float(mu)
    if not np.all(np.isfinite(out)):
        raise OverflowError("RevIN inverse overflowed float64")
    return np.asarray(out, dtype=np.float64)


def verify_affine_equivariance(
    forecast_fn: Callable[[NDArray[np.float64]], NDArray[Any]],
    series: NDArray[Any],
    *,
    alpha: float = 3.5,
    beta: float = 500.0,
    scale_only: bool = False,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> CheckResult:
    """Verify positive-affine equivariance F(alpha * x + beta) == alpha * F(x) + beta."""
    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    if not isinstance(scale_only, bool):
        raise ValueError(f"scale_only must be a bool, got {scale_only!r}")
    if isinstance(alpha, (bool, np.bool_)) or not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {alpha!r}")
    if isinstance(beta, (bool, np.bool_)) or not math.isfinite(float(beta)):
        raise ValueError(f"beta must be finite, got {beta!r}")
    eff_alpha = float(alpha)
    eff_beta = 0.0 if scale_only else float(beta)
    if eff_alpha == 1.0 and eff_beta == 0.0:
        raise ValueError("Affine transform cannot be the identity (alpha=1, beta=0)")

    raw_x = np.asarray(series)
    if np.iscomplexobj(raw_x) or raw_x.dtype.kind not in "iuf":
        raise ValueError(f"series must be real numeric, got dtype={raw_x.dtype}")
    x = np.array(raw_x, dtype=np.float64, copy=True)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("series must be finite and non-empty")

    with np.errstate(over="ignore", invalid="ignore"):
        x_trans = eff_alpha * x + eff_beta
    if not np.all(np.isfinite(x_trans)) or np.array_equal(x_trans, x):
        return CheckResult(
            check_id="LL_REVIN_AFFINE_EQUIVARIANCE",
            name="Positive-Affine Group Equivariance",
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.LOW,
            summary="Transformed input overflowed or collapsed identically onto original input.",
        )

    check_id = "LL_REVIN_AFFINE_EQUIVARIANCE"
    name = "Positive-Affine Group Equivariance"

    y_base, err = extract_real_array(forecast_fn(x.copy()), check_id=check_id, name=name, label="F(x)")
    if err is not None or y_base is None:
        return err  # type: ignore[return-value]
    y_trans, err = extract_real_array(forecast_fn(x_trans.copy()), check_id=check_id, name=name, label="F(T(x))")
    if err is not None or y_trans is None:
        return err  # type: ignore[return-value]

    y_base_f = np.asarray(y_base, dtype=np.float64)
    y_trans_f = np.asarray(y_trans, dtype=np.float64)
    if not (np.all(np.isfinite(y_base_f)) and np.all(np.isfinite(y_trans_f))):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.FALSIFIED,
            kind=FindingKind.DEFECT,
            severity=Severity.CRITICAL,
            summary="Non-finite forecast encountered during affine equivariance probe.",
        )
    if y_base_f.shape != y_trans_f.shape:
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.CONTRACT_BREACH,
            kind=FindingKind.CONTRACT_BREACH,
            severity=Severity.HIGH,
            summary=f"Forecast shape changed under affine transform: {y_base_f.shape} -> {y_trans_f.shape}.",
        )

    with np.errstate(over="ignore", invalid="ignore"):
        expected = eff_alpha * y_base_f + eff_beta
    if not np.all(np.isfinite(expected)):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.LOW,
            summary="Expected affine-transformed forecast overflowed float64; probe outside representable domain.",
        )

    ok_arr, raw_diff = safe_elements_close(y_trans_f, expected, atol=atol_v, rtol=rtol_v)
    max_d = float(np.max(raw_diff))
    if not bool(np.all(ok_arr)):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.FALSIFIED,
            kind=FindingKind.DEFECT,
            severity=Severity.CRITICAL,
            summary=(
                f"Affine equivariance VIOLATED for T(x) = {eff_alpha}*x + {eff_beta}: "
                f"max |F(T(x)) - T(F(x))| = {max_d:.6g} (atol={atol_v:.1e}, rtol={rtol_v:.1e})."
            ),
            metrics={"alpha": eff_alpha, "beta": eff_beta, "scale_only": scale_only, "max_abs_err": max_d},
            remediation="Compute RevIN (loc, scale) strictly over unpadded observations and invert symmetrically.",
        )

    return CheckResult(
        check_id=check_id,
        name=name,
        verdict=Verdict.PROVEN,
        kind=FindingKind.CLEAN,
        severity=Severity.INFO,
        summary=f"Forecast satisfies T(x)={eff_alpha}*x+{eff_beta} equivariance (max_abs_err={max_d:.2e}).",
        metrics={"alpha": eff_alpha, "beta": eff_beta, "max_abs_err": max_d},
    )


def verify_revin_roundtrip(
    roundtrip_fn: Callable[[NDArray[np.float64]], NDArray[Any]],
    *,
    atol: float = 1e-7,
    rtol: float = 1e-5,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float64,
) -> CheckResult:
    """Verify exact RevIN round-trip bijectivity across normal, sub-tolerance & constant regimes.

    Uses span-based mean tolerance (`atol + rtol * x_span + 8 * eps_dtype * max|x|`) so uniform
    bias bugs (`x + 1e-4`) are caught while respecting `dtype` ULP precision (float32 or float64).
    """
    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    dt = np.dtype(dtype)
    eps_dt = float(np.finfo(dt).eps) if dt.kind == "f" else float(np.finfo(np.float64).eps)
    check_id = "LL_REVIN_ROUNDTRIP"
    name = "RevIN Symmetric Round-Trip Bijectivity"

    # Choose sub-tolerance offset resolvable in target dtype (0.0 offset for float32 so ±4e-7 is exact!)
    sub_offset = 100.0 if dt == np.dtype(np.float64) else 0.0
    regimes: list[tuple[str, NDArray[np.float64]]] = [
        ("normal_scale", np.linspace(10.0, 20.0, 16, dtype=np.float64)),
        ("sub_tolerance_tiny_var", sub_offset + np.linspace(-4e-7, 4e-7, 16, dtype=np.float64)),
        ("constant_series", np.full(16, 42.0, dtype=np.float64)),
    ]

    worst_rel = 0.0
    for regime_name, x in regimes:
        rec_raw, err = extract_real_array(
            roundtrip_fn(x.copy()), check_id=check_id, name=name, label=f"roundtrip({regime_name})"
        )
        if err is not None or rec_raw is None:
            return err  # type: ignore[return-value]
        rec = np.asarray(rec_raw, dtype=np.float64)

        if rec.shape != x.shape:
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.CONTRACT_BREACH,
                kind=FindingKind.CONTRACT_BREACH,
                severity=Severity.HIGH,
                summary=f"RevIN round-trip changed shape in `{regime_name}`: {x.shape} -> {rec.shape}.",
            )
        if not np.all(np.isfinite(rec)):
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=f"RevIN round-trip produced NaN/Inf in `{regime_name}` (division by zero variance).",
                metrics={"failed_regime": regime_name},
            )

        x_dev = x - float(np.mean(x))
        r_dev = rec - float(np.mean(rec))
        x_span = float(np.max(np.abs(x_dev)))
        r_span = float(np.max(np.abs(r_dev)))
        abs_err = float(np.max(np.abs(rec - x)))
        dev_err = float(np.max(np.abs(r_dev - x_dev)))
        collapse_ratio = (x_span / max(r_span, 1e-30)) if x_span > 0.0 else 1.0

        # Tight span-anchored tolerance + explicit dtype ULP floor (catches `x + 1e-4` bias!)
        ulp_floor = 8.0 * eps_dt * float(np.max(np.abs(x)))
        abs_bound = atol_v + rtol_v * x_span + ulp_floor
        dev_bound = rtol_v * x_span + ulp_floor + 1e-12
        mean_ok = abs_err <= abs_bound
        span_ok = (x_span == 0.0 and r_span <= abs_bound) or (dev_err <= dev_bound)
        if not (mean_ok and span_ok):
            failure_kind = "amplitude_collapse" if (x_span > 0.0 and r_span < 0.5 * x_span) else "reconstruction_drift"
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=(
                    f"RevIN round-trip FAILED ({failure_kind}) in `{regime_name}`: max_abs_err={abs_err:.3e} "
                    f"(bound={abs_bound:.3e}), span {x_span:.3e} -> {r_span:.3e} (ratio={collapse_ratio:.2e}x)."
                ),
                metrics={
                    "failed_regime": regime_name,
                    "failure_kind": failure_kind,
                    "max_abs_err": abs_err,
                    "abs_bound": abs_bound,
                    "input_span": x_span,
                    "output_span": r_span,
                    "collapse_ratio": collapse_ratio,
                },
                remediation="Use the exact same clamped `safe_scale` in BOTH forward normalization and reverse denormalization.",
            )
        if x_span > 0.0:
            worst_rel = max(worst_rel, dev_err / x_span)

    return CheckResult(
        check_id=check_id,
        name=name,
        verdict=Verdict.PROVEN,
        kind=FindingKind.CLEAN,
        severity=Severity.INFO,
        summary=f"RevIN round-trip is bijective across normal, sub-tolerance, and constant regimes (max_rel_dev_err={worst_rel:.2e}).",
        metrics={"max_rel_dev_err": worst_rel, "regimes_passed": len(regimes)},
    )


def verify_masked_nan_isolation(
    masked_fn: Callable[[NDArray[np.float64], NDArray[np.bool_]], NDArray[Any]],
    series: NDArray[Any],
    observed_mask: NDArray[Any],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> CheckResult:
    """Verify IEEE-754 masked-NaN & multi-slot asymmetric masked-value isolation."""
    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    raw_x = np.asarray(series)
    if np.iscomplexobj(raw_x) or raw_x.dtype.kind not in "iuf":
        raise ValueError(f"series must be real numeric, got dtype={raw_x.dtype}")
    x = np.array(raw_x, dtype=np.float64, copy=True)
    valid = _validate_real_mask(observed_mask, x.shape)

    check_id = "LL_MASKED_NAN_ISOLATION"
    name = "IEEE-754 Masked-NaN & Masked-Value Isolation"

    if np.all(valid):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.LOW,
            summary="No masked (False/0) positions exist in observed_mask; cannot probe masked-slot isolation.",
        )
    if not np.any(valid):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.LOW,
            summary="No observed (True/1) positions exist in observed_mask; cannot probe masked-slot isolation.",
        )
    if not np.all(np.isfinite(x[valid])):
        raise ValueError("Unmasked (observed) positions of `series` must be finite")

    base_in = np.where(valid, x, 0.0)
    base_out, err = extract_real_array(
        masked_fn(base_in.copy(), valid.copy()), check_id=check_id, name=name, label="zero_masked_baseline"
    )
    if err is not None or base_out is None:
        return err  # type: ignore[return-value]
    base_f = np.asarray(base_out, dtype=np.float64)
    if not np.all(np.isfinite(base_f)):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.FALSIFIED,
            kind=FindingKind.DEFECT,
            severity=Severity.CRITICAL,
            summary="Zero-filled masked baseline already contains NaN/Inf values.",
        )

    # Build BOTH uniform sentinels (NaN, Inf, 1e6) AND asymmetric multi-slot probes (catches x[0] - x[1] cancellation!)
    masked_idx = np.flatnonzero(~valid.reshape(-1))
    rng = np.random.default_rng(2026)
    asym_vals = rng.uniform(-1e5, 1e5, size=masked_idx.size)
    asym_in = base_in.reshape(-1).copy()
    asym_in[masked_idx] = asym_vals

    single_slot_in = base_in.reshape(-1).copy()
    single_slot_in[masked_idx[0]] = 12345.6789

    probes: list[tuple[str, NDArray[np.float64]]] = [
        ("nan_sentinel", np.where(valid, x, float("nan"))),
        ("inf_sentinel", np.where(valid, x, float("inf"))),
        ("huge_sentinel", np.where(valid, x, 1e6)),
        ("asymmetric_multi_slot", asym_in.reshape(x.shape)),
        ("single_masked_slot", single_slot_in.reshape(x.shape)),
    ]

    worst_diff = 0.0
    for sname, pert_in in probes:
        pert_raw, err = extract_real_array(
            masked_fn(pert_in.copy(), valid.copy()), check_id=check_id, name=name, label=f"probe({sname})"
        )
        if err is not None or pert_raw is None:
            return err  # type: ignore[return-value]
        pert_f = np.asarray(pert_raw, dtype=np.float64)

        if pert_f.shape != base_f.shape:
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.CONTRACT_BREACH,
                kind=FindingKind.CONTRACT_BREACH,
                severity=Severity.HIGH,
                summary=f"Output shape changed under `{sname}`: {base_f.shape} -> {pert_f.shape}.",
            )
        if not np.all(np.isfinite(pert_f)):
            nf = int(pert_f.size - np.count_nonzero(np.isfinite(pert_f)))
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=(
                    f"MASKED-SLOT POISONING: placing `{sname}` in masked-out positions poisoned "
                    f"{nf}/{pert_f.size} output entries ({100.0 * nf / pert_f.size:.1f}%) to NaN/Inf "
                    "(classic IEEE-754 `NaN * 0.0 = NaN` multiplication bug)."
                ),
                metrics={
                    "failed_sentinel": sname,
                    "non_finite_count": nf,
                    "total_outputs": int(pert_f.size),
                    "poison_fraction": nf / float(pert_f.size),
                },
                remediation="Sanitize masked positions with `np.where(valid, x, 0.0)` / `torch.where` BEFORE any arithmetic.",
            )
        ok_arr, raw_diff = safe_elements_close(base_f, pert_f, atol=atol_v, rtol=rtol_v)
        max_d = float(np.max(raw_diff))
        if not bool(np.all(ok_arr)):
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=f"Masked-out probe `{sname}` leaked into unmasked computation (max_abs_diff={max_d:.6g}).",
                metrics={"failed_sentinel": sname, "max_abs_diff": max_d},
                remediation="Exclude masked positions from normalization statistics and re-zero masked slots after scaling.",
            )
        worst_diff = max(worst_diff, max_d)

    return CheckResult(
        check_id=check_id,
        name=name,
        verdict=Verdict.PROVEN,
        kind=FindingKind.CLEAN,
        severity=Severity.INFO,
        summary=f"Masked slots are isolated across all {len(probes)} sentinel & asymmetric probes (max_abs_diff={worst_diff:.2e}).",
        metrics={"max_abs_diff": worst_diff, "masked_slots": int(masked_idx.size), "probes_passed": len(probes)},
    )


def verify_dropped_prefix_isolation(
    forecast_fn: Callable[[NDArray[np.float64]], NDArray[Any]],
    series: NDArray[Any],
    spec: PatchSpec,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> CheckResult:
    """Verify that mutating ANY uncovered patch step (prefix, suffix, or internal stride gap) leaves forecasts invariant."""
    spec.validate()
    atol_v = validate_tolerance(atol, "atol")
    rtol_v = validate_tolerance(rtol, "rtol")
    raw_x = np.asarray(series)
    if np.iscomplexobj(raw_x) or raw_x.dtype.kind not in "iuf":
        raise ValueError(f"series must be real numeric, got dtype={raw_x.dtype}")
    x = np.array(raw_x, dtype=np.float64, copy=True)
    if x.ndim < 1 or x.shape[0] != spec.context_length:
        raise ValueError(f"series length ({x.shape[0] if x.ndim >= 1 else 0}) must equal spec.context_length ({spec.context_length})")
    if not np.all(np.isfinite(x)):
        raise ValueError("series must be finite")

    check_id = "LL_PATCH_DROP_ISOLATION"
    name = "Patch-Drop Receptive-Cone Isolation"

    uncovered = spec.uncovered_indices()
    if not uncovered:
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.INFO,
            summary=(
                f"PatchSpec(L={spec.context_length}, P={spec.patch_length}, S={spec.patch_stride}) "
                "covers all context steps (0 uncovered steps)."
            ),
            metrics={"uncovered_steps": 0, "num_patches": spec.num_patches},
        )

    y_base, err = extract_real_array(forecast_fn(x.copy()), check_id=check_id, name=name, label="baseline")
    if err is not None or y_base is None:
        return err  # type: ignore[return-value]
    y_base_f = np.asarray(y_base, dtype=np.float64)
    if not np.all(np.isfinite(y_base_f)):
        return CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.FALSIFIED,
            kind=FindingKind.DEFECT,
            severity=Severity.CRITICAL,
            summary="Baseline forecast already contains NaN/Inf.",
        )

    # Probe BOTH a non-uniform vector across all uncovered indices AND individual coordinate flips
    # (catches common-mode cancellation `x[0] - x[1]`, `min`/`median` leaks, and internal stride gaps!)
    scale = max(float(np.max(np.abs(x))), 1.0)
    rng = np.random.default_rng(77)

    probes: list[tuple[str, NDArray[np.float64]]] = []
    # 1. Non-uniform positive + negative spread over all uncovered indices
    x_nonunif = x.copy()
    for k, idx in enumerate(uncovered):
        sign = 1.0 if k % 2 == 0 else -1.0
        step_delta = sign * (100.0 + 37.5 * (k + 1)) * max(1.0, 0.1 * scale)
        x_nonunif[idx] = x_nonunif[idx] + step_delta
        if np.array_equal(x_nonunif[idx], x[idx]):
            x_nonunif[idx] = np.nextafter(x_nonunif[idx], np.inf)
    probes.append(("nonuniform_uncovered", x_nonunif))

    # 2. All-negative massive drop (exposes min/median leaks on constant series!)
    x_neg = x.copy()
    for idx in uncovered:
        x_neg[idx] = -1e5 * max(1.0, scale) - float(rng.uniform(1.0, 100.0))
    probes.append(("negative_uncovered", x_neg))

    # 3. Single-index probe on first & last uncovered step (catches pairwise difference cancellation!)
    for idx in sorted({uncovered[0], uncovered[-1]}):
        x_one = x.copy()
        x_one[idx] = x_one[idx] + max(100.0, 0.25 * scale)
        if np.array_equal(x_one[idx], x[idx]):
            x_one[idx] = np.nextafter(x_one[idx], np.inf)
        probes.append((f"single_step_{idx}", x_one))

    worst_diff = 0.0
    side_label = "prefix" if spec.drop_prefix else "suffix"
    for pname, x_pert in probes:
        y_pert, err = extract_real_array(forecast_fn(x_pert.copy()), check_id=check_id, name=name, label=f"probe({pname})")
        if err is not None or y_pert is None:
            return err  # type: ignore[return-value]
        y_pert_f = np.asarray(y_pert, dtype=np.float64)
        if y_pert_f.shape != y_base_f.shape:
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.CONTRACT_BREACH,
                kind=FindingKind.CONTRACT_BREACH,
                severity=Severity.HIGH,
                summary=f"Forecast shape changed under uncovered-step probe `{pname}`: {y_base_f.shape} -> {y_pert_f.shape}.",
            )
        if not np.all(np.isfinite(y_pert_f)):
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=f"Uncovered-step perturbation `{pname}` produced non-finite forecast.",
            )
        ok_arr, raw_diff = safe_elements_close(y_base_f, y_pert_f, atol=atol_v, rtol=rtol_v)
        max_d = float(np.max(raw_diff))
        if not bool(np.all(ok_arr)):
            return CheckResult(
                check_id=check_id,
                name=name,
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=(
                    f"UNCOVERED-STEP LEAK ({side_label}/gap): mutating uncovered step(s) {uncovered} "
                    f"under `{pname}` shifted forecast by {max_d:.6g} (scaler included dropped steps)."
                ),
                metrics={
                    "uncovered_steps": len(uncovered),
                    "uncovered_indices": uncovered[:32],
                    "failed_probe": pname,
                    "num_patches": spec.num_patches,
                    "max_abs_diff": max_d,
                },
                remediation="Trim uncovered prefix/suffix steps BEFORE computing RevIN/instance normalization statistics.",
            )
        worst_diff = max(worst_diff, max_d)

    return CheckResult(
        check_id=check_id,
        name=name,
        verdict=Verdict.PROVEN,
        kind=FindingKind.CLEAN,
        severity=Severity.INFO,
        summary=f"Mutating {len(uncovered)} uncovered {side_label}/gap step(s) left forecast invariant (max_abs_diff={worst_diff:.2e}).",
        metrics={"uncovered_steps": len(uncovered), "max_abs_diff": worst_diff, "probes_passed": len(probes)},
    )
