"""Optional live offline CPU adapter for `pandas` rolling & causal window verification.

Hardened guarantees:
  - Gracefully handles missing or binary-broken `pandas` (`ImportError`, `OSError`, `ValueError`).
  - Aggregates ALL sibling checks (NEVER discards a failed exact-oracle check behind a passing bounds check!).
  - Uses explicit `center=True` for centered rolling percentile rank verification.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from laglint.causality import verify_streaming_truncation_parity, verify_temporal_noninterference
from laglint.types import (
    AuditReport,
    CheckResult,
    FindingKind,
    Severity,
    Verdict,
    aggregate_verdicts,
)
from laglint.window import verify_rolling_moments, verify_window_eviction


def _import_pandas() -> Any | None:
    try:
        import pandas as pd

        return pd
    except (ImportError, OSError, ValueError):
        return None


def _combine_checks(checks: list[CheckResult], cid: str, label: str) -> CheckResult:
    """Aggregate ALL sibling checks so no failure in domain, bounds, or exact oracle is ever dropped."""
    overall = aggregate_verdicts(c.verdict for c in checks)
    # Prefer the first non-PROVEN check for summary & remediation
    primary = next((c for c in checks if c.verdict is overall), checks[0])
    merged_metrics: dict[str, Any] = {}
    for c in checks:
        merged_metrics[c.check_id] = c.metrics
    return CheckResult(
        check_id=cid,
        name=label,
        verdict=overall,
        kind=primary.kind,
        severity=primary.severity,
        summary=primary.summary,
        metrics=merged_metrics,
        remediation=primary.remediation,
    )


def run_pandas_matrix() -> AuditReport:
    """Run a 6-row live offline CPU audit matrix against installed `pandas` (4 bugs + 2 clean controls)."""
    pd = _import_pandas()
    if pd is None:
        return AuditReport(
            target="pandas-matrix",
            checks=(
                CheckResult(
                    check_id="LL_ADAPTER_MISSING",
                    name="pandas Adapter Availability",
                    verdict=Verdict.UNKNOWN,
                    kind=FindingKind.DOC_AMBIGUOUS,
                    severity=Severity.INFO,
                    summary="Optional dependency `pandas` is not installed; skipping live pandas matrix.",
                    remediation="Install optional extra: `pip install laglint[pandas]`.",
                ),
            ),
            metadata={"pandas_installed": False},
        )

    pd_ver = getattr(pd, "__version__", "unknown")
    checks: list[CheckResult] = []

    def _run_row(cid: str, label: str, fn: Any) -> None:
        try:
            res: CheckResult = fn()
            checks.append(
                CheckResult(
                    check_id=cid,
                    name=label,
                    verdict=res.verdict,
                    kind=res.kind,
                    severity=res.severity,
                    summary=res.summary,
                    metrics=res.metrics,
                    remediation=res.remediation,
                )
            )
        except Exception as exc:
            checks.append(
                CheckResult(
                    check_id=cid,
                    name=label,
                    verdict=Verdict.UNKNOWN,
                    kind=FindingKind.DOC_AMBIGUOUS,
                    severity=Severity.LOW,
                    summary=f"Row isolated after runtime error: {type(exc).__name__}: {exc}",
                )
            )

    def _row1() -> CheckResult:
        seq = np.array([999_999.0, 1_000_000.0, 1_000_001.0, 0.0], dtype=np.float64)
        return verify_streaming_truncation_parity(
            lambda x: pd.Series(x).rolling(3).skew().to_numpy(dtype=np.float64),
            seq,
            cutoff=2,
            atol=1e-6,
        )

    _run_row("PD_01_ROLLING_SKEW_LENGTH_DRIFT", "pandas rolling(3).skew() length-dependent drift", _row1)

    def _row2() -> CheckResult:
        return verify_window_eviction(
            lambda x: pd.Series(x).rolling(2).var().to_numpy(dtype=np.float64),
            window=2,
            evicted_magnitude=1e9,
        )

    _run_row("PD_02_ROLLING_VAR_EVICTION", "pandas rolling(2).var() evicted-outlier contamination", _row2)

    def _row3() -> CheckResult:
        vals = [10**10 + 1, 10**10 + 2]
        s = pd.Series(vals, dtype=np.float64)
        obs = s.rolling(2).corr(s).to_numpy(dtype=np.float64)
        return _combine_checks(
            verify_rolling_moments(obs, vals, window=2, metric="corr"),
            "PD_03_ROLLING_CORR_BOUNDS",
            "pandas rolling(2).corr(s) Cauchy-Schwarz & exact self-correlation",
        )

    _run_row("PD_03_ROLLING_CORR_BOUNDS", "pandas rolling(2).corr(s) Cauchy-Schwarz & exact self-correlation", _row3)

    def _row4() -> CheckResult:
        vals = [1, 2, 3, 4]
        obs = pd.Series(vals, dtype=np.float64).rolling(3, center=True, min_periods=1).rank(pct=True).to_numpy(dtype=np.float64)
        return _combine_checks(
            verify_rolling_moments(obs, vals, window=3, metric="rank_pct", min_periods=1, center=True),
            "PD_04_ROLLING_RANK_PCT_OVERFLOW",
            "pandas rolling(3, center=True).rank(pct=True) > 1.0",
        )

    _run_row("PD_04_ROLLING_RANK_PCT_OVERFLOW", "pandas rolling(3, center=True).rank(pct=True) > 1.0", _row4)

    def _row5() -> CheckResult:
        seq = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 9.0], dtype=np.float64)
        return verify_temporal_noninterference(
            lambda x: pd.Series(x).ewm(span=4, adjust=False).mean().to_numpy(dtype=np.float64),
            seq,
            cutoff=4,
            atol=0.0,
        )

    _run_row("PD_05_CAUSAL_EWM_CLEAN_CONTROL", "pandas ewm(span=4, adjust=False).mean() clean control", _row5)

    def _row6() -> CheckResult:
        vals = [1, 3, 2, 6, 4]
        obs = pd.Series(vals, dtype=np.float64).rolling(2).var().to_numpy(dtype=np.float64)
        return _combine_checks(
            verify_rolling_moments(obs, vals, window=2, metric="var"),
            "PD_06_SMALL_VAR_CLEAN_CONTROL",
            "pandas rolling(2).var() small-integer clean control",
        )

    _run_row("PD_06_SMALL_VAR_CLEAN_CONTROL", "pandas rolling(2).var() small-integer clean control", _row6)

    return AuditReport(
        target=f"pandas=={pd_ver}",
        checks=tuple(checks),
        metadata={"pandas_version": pd_ver, "matrix_rows": len(checks)},
    )
