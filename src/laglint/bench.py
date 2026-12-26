"""LagLintBench: 26-case deterministic temporal causality & RevIN conformance benchmark (`-O` safe).

Structural credibility guarantees:
  - EVERY case receives actual CheckResult(s) and strictly enforces BOTH the exact required
    `check_id` AND the expected `Verdict` (missing or duplicate check IDs fail immediately —
    NEVER mapped to `Verdict.UNKNOWN`!).
  - Independent hardcoded rational ground truths in `TN03` (zero oracle-on-oracle circularity).
  - Thread-safe local patching of `_import_pandas` in `UNK04` (never mutates global `builtins.__import__`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any
from unittest.mock import patch

import numpy as np

from laglint.adapters import pandas_adapter
from laglint.causality import (
    make_nonstationary_series,
    verify_entity_isolation,
    verify_point_in_time_ledger,
    verify_streaming_truncation_parity,
    verify_temporal_noninterference,
)
from laglint.revin import (
    reference_revin_forward,
    reference_revin_inverse,
    verify_affine_equivariance,
    verify_dropped_prefix_isolation,
    verify_masked_nan_isolation,
    verify_revin_roundtrip,
)
from laglint.types import (
    AuditReport,
    AvailabilityRecord,
    CheckResult,
    FindingKind,
    PatchSpec,
    Severity,
    Verdict,
)
from laglint.window import (
    exact_rolling_var_rational,
    verify_rolling_moments,
    verify_window_eviction,
)


@dataclass(frozen=True)
class BenchCase:
    """Single deterministic benchmark case and its expected ground-truth verdict."""

    case_id: str
    category: str
    required_check_id: str
    expected: Verdict
    observed: Verdict | None
    passed: bool
    summary: str


@dataclass(frozen=True)
class BenchSummary:
    """Aggregated LagLintBench confusion-matrix report."""

    cases: tuple[BenchCase, ...]
    elapsed_ms: float
    tp: int
    tn: int
    fp: int
    fn: int
    unk_matched: int
    unk_total: int
    con_matched: int
    con_total: int

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    @property
    def total_count(self) -> int:
        return len(self.cases)

    @property
    def all_passed(self) -> bool:
        return self.passed_count == self.total_count

    def to_audit_report(self) -> AuditReport:
        checks = tuple(
            CheckResult(
                check_id=c.case_id,
                name=f"[{c.category}] {c.case_id}",
                verdict=Verdict.PROVEN if c.passed else Verdict.FALSIFIED,
                kind=FindingKind.CLEAN if c.passed else FindingKind.DEFECT,
                severity=Severity.INFO if c.passed else Severity.CRITICAL,
                summary=c.summary,
                metrics={
                    "required_check_id": c.required_check_id,
                    "expected": c.expected.value,
                    "observed": c.observed.value if c.observed is not None else "MISSING_OR_DUPLICATE",
                },
            )
            for c in self.cases
        )
        return AuditReport(
            target="LagLintBench",
            checks=checks,
            metadata={
                "elapsed_ms": round(self.elapsed_ms, 3),
                "passed": self.passed_count,
                "total": self.total_count,
                "tp": self.tp,
                "tn": self.tn,
                "fp": self.fp,
                "fn": self.fn,
                "unk_matched": self.unk_matched,
                "unk_total": self.unk_total,
                "con_matched": self.con_matched,
                "con_total": self.con_total,
            },
        )


def _extract_exact_verdict(
    result_or_list: CheckResult | list[CheckResult] | tuple[CheckResult, ...],
    required_check_id: str,
) -> Verdict | None:
    """Return the verdict of the unique CheckResult matching `required_check_id`, or `None` if absent/duplicated."""
    items = [result_or_list] if isinstance(result_or_list, CheckResult) else list(result_or_list)
    matches = [c for c in items if c.check_id == required_check_id]
    if len(matches) != 1:
        return None
    return matches[0].verdict


def _causal_ema(x: np.ndarray[Any, Any], alpha: float = 0.4) -> np.ndarray[Any, Any]:
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, x.size):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def run_bench() -> BenchSummary:
    """Execute all 26 deterministic LagLintBench cases (pure Python + NumPy, `-O` safe)."""
    t0 = time.perf_counter()
    raw_cases: list[tuple[str, str, str, Verdict, Verdict | None, str]] = []

    def add(
        cid: str,
        cat: str,
        req_id: str,
        expected: Verdict,
        res: CheckResult | list[CheckResult] | tuple[CheckResult, ...],
        summary: str,
    ) -> None:
        obs = _extract_exact_verdict(res, req_id)
        raw_cases.append((cid, cat, req_id, expected, obs, summary))

    seq = make_nonstationary_series(16)

    # --- 14 TRUE POSITIVES (Controlled Mutants -> EXACT detecting check_id MUST fire FALSIFIED) ---

    c1 = verify_temporal_noninterference(lambda x: np.roll(x, -1), seq, cutoff=8)
    add("TP01_SHIFT_NEG1_LOOKAHEAD", "causality", "LL_TEMPORAL_NONINTERFERENCE", Verdict.FALSIFIED, c1, "Future shift(-1) caught by fixed-shape noninterference")

    def _centered_ma3(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        out = x.copy()
        out[1:-1] = (x[:-2] + x[1:-1] + x[2:]) / 3.0
        return out

    c2 = verify_temporal_noninterference(_centered_ma3, seq, cutoff=8)
    add("TP02_CENTERED_ROLLING_LEAK", "causality", "LL_TEMPORAL_NONINTERFERENCE", Verdict.FALSIFIED, c2, "Centered 3-step moving average leaks t+1")

    c3 = verify_streaming_truncation_parity(lambda x: x - np.mean(x), seq, cutoff=8)
    add("TP03_GLOBAL_SCALER_LEAK", "causality", "LL_STREAMING_TRUNCATION", Verdict.FALSIFIED, c3, "Global full-series mean subtraction leaks future mean")

    c4 = verify_point_in_time_ledger(
        [AvailabilityRecord("acct_1", "revenue_q4", event_time=90, available_time=105, prediction_time=100)]
    )
    add("TP04_PIT_PUBLICATION_LAG", "causality", "LL_PIT_AVAILABILITY", Verdict.FALSIFIED, c4, "Restatement available at t=105 used for prediction at t=100")

    def _batch_clamp_leak(batch: list[np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
        all_nonneg = all(float(np.min(s)) >= 0.0 for s in batch)
        preds = [s - 3.0 for s in batch]
        if all_nonneg:
            preds = [np.maximum(0.0, p) for p in preds]
        return np.stack(preds, axis=0)

    c5 = verify_entity_isolation(_batch_clamp_leak, np.array([1.0, 2.0, 3.0]), np.array([-5.0, -2.0, -1.0]))
    add("TP05_CROSS_ENTITY_CLAMP_LEAK", "causality", "LL_ENTITY_ISOLATION", Verdict.FALSIFIED, c5, "Negative partner disabled non-negativity clamp on positive entity")

    def _naive_sliding_var2(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        out = np.full(x.size, np.nan, dtype=np.float64)
        s1 = x[0] + x[1]
        s2 = x[0] * x[0] + x[1] * x[1]
        out[1] = max(0.0, (s2 - s1 * s1 / 2.0))
        for i in range(2, x.size):
            s1 += x[i] - x[i - 2]
            s2 += x[i] * x[i] - x[i - 2] * x[i - 2]
            out[i] = max(0.0, (s2 - s1 * s1 / 2.0))
        return out

    c6 = verify_window_eviction(_naive_sliding_var2, window=2, evicted_magnitude=1e9)
    add("TP06_WINDOW_EVICTION_CANCELLATION", "window", "LL_WINDOW_EVICTION", Verdict.FALSIFIED, c6, "Evicted 1e9 outlier wiped naive sliding var([1,2]) from 0.5 to 0.0")

    r7 = verify_rolling_moments(np.array([np.nan, -65536.0]), [10**10 + 1, 10**10 + 2], window=2, metric="corr")
    add("TP07_CAUCHY_SCHWARZ_CORR_BREACH", "window", "LL_MOMENT_BOUNDS", Verdict.FALSIFIED, r7, "Self-correlation -65536 violates Cauchy-Schwarz [-1, 1]")

    r8 = verify_rolling_moments(np.array([0.5, 1.0, 1.0, 1.5]), [1, 2, 3, 4], window=3, metric="rank_pct", min_periods=1, center=True)
    add("TP08_RANK_PCT_OVERFLOW", "window", "LL_MOMENT_BOUNDS", Verdict.FALSIFIED, r8, "Rolling percentile rank 1.5 violates (0, 1] probability bound")

    r9 = verify_rolling_moments(
        np.array([np.nan, np.nan, 549.3667015, -1.7320508]),
        [999_999, 1_000_000, 1_000_001, 0],
        window=3,
        metric="skew",
    )
    add("TP09_SYMMETRIC_SKEW_EXPLOSION", "window", "LL_MOMENT_EXACT", Verdict.FALSIFIED, r9, "Symmetric window [999999,1e6,1000001] skew 549.37 vs exact 0.0")

    def _zero_pad_revin_forecast(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        padded = np.concatenate([np.zeros(48), x])
        mu = float(np.mean(padded))
        sd = float(np.std(padded)) + 1e-6
        z = (x - mu) / sd
        return np.array([float(np.mean(z)) * sd + mu + 0.1 * sd])

    c10 = verify_affine_equivariance(_zero_pad_revin_forecast, np.linspace(1.0, 2.0, 16), alpha=1.0, beta=500.0)
    add("TP10_ZERO_PAD_REVIN_SHIFT_BREAK", "revin", "LL_REVIN_AFFINE_EQUIVARIANCE", Verdict.FALSIFIED, c10, "Front zero-padding before RevIN breaks +500 shift equivariance")

    def _asymmetric_revin_rt(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        mu = float(np.mean(x))
        raw_sigma = float(np.std(x))
        safe_scale = 1.0 if raw_sigma < 1e-6 else raw_sigma
        z = (x - mu) / safe_scale
        return np.asarray(z * raw_sigma + mu, dtype=np.float64)

    c11 = verify_revin_roundtrip(_asymmetric_revin_rt)
    add("TP11_REVIN_ASYMMETRIC_FLOOR", "revin", "LL_REVIN_ROUNDTRIP", Verdict.FALSIFIED, c11, "Asymmetric safe_scale/raw_scale collapses sub-tolerance amplitude")

    def _leaky_nan_mult(vals: np.ndarray[Any, Any], valid_mask: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        masked = vals * valid_mask.astype(np.float64)
        return np.array([float(np.sum(masked) / max(1, int(np.sum(valid_mask))))])

    m12 = np.ones(16, dtype=bool)
    m12[0] = False
    c12 = verify_masked_nan_isolation(_leaky_nan_mult, np.linspace(1.0, 5.0, 16), m12)
    add("TP12_MASKED_NAN_MULT_POISON", "revin", "LL_MASKED_NAN_ISOLATION", Verdict.FALSIFIED, c12, "IEEE-754 NaN * 0.0 = NaN poisoned output despite mask=0")

    def _pre_drop_scaler_forecast(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        mu = float(np.mean(x))
        patches = x[6:].reshape(3, 8)
        return np.array([float(np.mean(patches - mu)) + 0.5 * mu])

    c13 = verify_dropped_prefix_isolation(_pre_drop_scaler_forecast, np.ones(30), PatchSpec(30, 8, 8, drop_prefix=True))
    add("TP13_PATCH_DROPPED_PREFIX_LEAK", "revin", "LL_PATCH_DROP_ISOLATION", Verdict.FALSIFIED, c13, "Mutating dropped prefix [0..5] shifted forecast via pre-drop scaler")

    def _future_triggers_nan(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        out = x.copy()
        if float(np.max(x)) > 500.0:
            out[2] = np.nan
        return out

    c14 = verify_temporal_noninterference(_future_triggers_nan, seq, cutoff=8)
    add("TP14_ASYMMETRIC_NAN_NO_BYPASS", "causality", "LL_TEMPORAL_NONINTERFERENCE", Verdict.FALSIFIED, c14, "Future-triggered prefix NaN rejected (zero NaN bypass)")

    # --- 6 TRUE NEGATIVES (Clean Conformant Oracles -> PROVEN with exact check_id + independent ground truth) ---

    t1a = verify_temporal_noninterference(_causal_ema, seq, cutoff=8, atol=0.0, rtol=0.0)
    t1b = verify_streaming_truncation_parity(_causal_ema, seq, cutoff=8, atol=0.0, rtol=0.0)
    tn1_res = t1a if (t1a.verdict is Verdict.PROVEN and t1b.verdict is Verdict.PROVEN) else (t1b if t1a.verdict is Verdict.PROVEN else t1a)
    add("TN01_CAUSAL_EMA_EXACT", "causality", "LL_TEMPORAL_NONINTERFERENCE", Verdict.PROVEN, tn1_res, "Causal EMA passes fixed-shape & streaming parity bit-exactly (atol=0, rtol=0)")

    t2 = verify_point_in_time_ledger(
        [
            AvailabilityRecord("store_1", "sales", event_time=10, available_time=10, prediction_time=12),
            AvailabilityRecord("store_1", "weather_forecast_t15", event_time=15, available_time=11, prediction_time=12),
        ]
    )
    add("TN02_PIT_FUTURE_KNOWN_COVARIATE", "causality", "LL_PIT_AVAILABILITY", Verdict.PROVEN, t2, "Future-known covariate with available_time <= prediction_time passes")

    # TN03: Independent hardcoded exact rational ground truths (zero oracle-on-oracle circularity!)
    rat_check = exact_rolling_var_rational(np.array([2**53, 2**53 + 1], dtype=np.int64), window=2)
    rat_ev = exact_rolling_var_rational([10**9, 1, 2], window=2)
    independent_ok = (
        rat_check == [None, Fraction(1, 2)]
        and rat_ev == [None, Fraction(999_999_998_000_000_001, 2), Fraction(1, 2)]
    )

    def _exact_var2_fn(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        rat = exact_rolling_var_rational(x, window=2)
        return np.array([np.nan if v is None else float(v) for v in rat], dtype=np.float64)

    t3 = verify_window_eviction(_exact_var2_fn, window=2, evicted_magnitude=1e9)
    if not independent_ok:
        t3 = CheckResult("LL_WINDOW_EVICTION", "exact var ground truth", Verdict.FALSIFIED, FindingKind.DEFECT, Severity.CRITICAL, "Independent Fraction ground truth failed")
    add("TN03_EXACT_RATIONAL_VAR_EVICTION", "window", "LL_WINDOW_EVICTION", Verdict.PROVEN, t3, "Independent Fraction ground truth (incl. 2^53+1) & eviction proven")

    def _clean_revin_rt(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        z, mu, sc = reference_revin_forward(x)
        return reference_revin_inverse(z, mu, sc)

    t4 = verify_revin_roundtrip(_clean_revin_rt)
    add("TN04_SYMMETRIC_REVIN_EXACT", "revin", "LL_REVIN_ROUNDTRIP", Verdict.PROVEN, t4, "Symmetric RevIN round-trip bijective across all 3 regimes")

    def _clean_masked(vals: np.ndarray[Any, Any], valid_mask: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        z, mu, sc = reference_revin_forward(vals, valid_mask)
        return np.array([mu, sc, float(np.sum(z))])

    t5 = verify_masked_nan_isolation(_clean_masked, np.linspace(1.0, 5.0, 16), m12)
    add("TN05_CLEAN_WHERE_NAN_ISOLATION", "revin", "LL_MASKED_NAN_ISOLATION", Verdict.PROVEN, t5, "np.where masked RevIN isolates NaN, Inf, 1e6 & asymmetric multi-slot probes")

    t6 = verify_entity_isolation(lambda b: np.stack([s * 2.0 for s in b], axis=0), np.array([1.0, 2.0]), np.array([-5.0, -1.0]))
    add("TN06_ENTITY_ISOLATION_CLEAN", "causality", "LL_ENTITY_ISOLATION", Verdict.PROVEN, t6, "Clean per-entity isolation across solo, [A,B], [B,A], and [A,C]")

    # --- 2 CONTRACT BREACHES (Explicit API/Type Contracts -> CONTRACT_BREACH) ---

    r_con1 = verify_rolling_moments(np.array([1.0 + 1j, 2.0 + 0j]), [1.0, 2.0], window=2, metric="var")
    add("CON01_COMPLEX_MOMENT_OUTPUT", "window", "LL_MOMENT_DOMAIN", Verdict.CONTRACT_BREACH, r_con1, "Complex rolling output rejected as CONTRACT_BREACH")

    c_con2 = verify_temporal_noninterference(lambda x: x[:3], seq, cutoff=8)
    add("CON02_OUTPUT_LENGTH_MISMATCH", "causality", "LL_TEMPORAL_NONINTERFERENCE", Verdict.CONTRACT_BREACH, c_con2, "Output length mismatch rejected as CONTRACT_BREACH")

    # --- 4 UNKNOWN CASES (Non-vacuity & Thread-Safe Missing-Adapter Execution -> UNKNOWN) ---

    c_unk1 = verify_temporal_noninterference(lambda x: np.full_like(x, np.nan), seq, cutoff=8)
    add("UNK01_ALL_NAN_PREFIX_VACUOUS", "causality", "LL_TEMPORAL_NONINTERFERENCE", Verdict.UNKNOWN, c_unk1, "All-NaN prefix returns UNKNOWN (never vacuous PROVEN)")

    c_unk2 = verify_point_in_time_ledger([])
    add("UNK02_EMPTY_PIT_LEDGER", "causality", "LL_PIT_AVAILABILITY", Verdict.UNKNOWN, c_unk2, "Empty availability ledger returns UNKNOWN")

    c_unk3 = verify_dropped_prefix_isolation(lambda x: np.array([float(np.mean(x))]), np.ones(32), PatchSpec(32, 8, 8, drop_prefix=True))
    add("UNK03_ZERO_DROPPED_PATCH_STEPS", "revin", "LL_PATCH_DROP_ISOLATION", Verdict.UNKNOWN, c_unk3, "Exact-divisible PatchSpec (0 uncovered steps) returns UNKNOWN")

    with patch.object(pandas_adapter, "_import_pandas", return_value=None):
        pd_rep = pandas_adapter.run_pandas_matrix()
    add("UNK04_OPTIONAL_PANDAS_ABSENT", "adapters", "LL_ADAPTER_MISSING", Verdict.UNKNOWN, list(pd_rep.checks), "run_pandas_matrix() with absent pandas returns LL_ADAPTER_MISSING UNKNOWN")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cases: list[BenchCase] = []
    tp = tn = fp = fn = unk_m = unk_t = con_m = con_t = 0
    for cid, cat, req_id, exp, obs, summary in raw_cases:
        passed = obs is exp
        cases.append(BenchCase(cid, cat, req_id, exp, obs, passed, summary))
        if exp is Verdict.FALSIFIED:
            if obs is Verdict.FALSIFIED:
                tp += 1
            else:
                fn += 1
        elif exp is Verdict.PROVEN:
            if obs is Verdict.PROVEN:
                tn += 1
            else:
                fp += 1
        elif exp is Verdict.UNKNOWN:
            unk_t += 1
            if obs is Verdict.UNKNOWN:
                unk_m += 1
        elif exp is Verdict.CONTRACT_BREACH:
            con_t += 1
            if obs is Verdict.CONTRACT_BREACH:
                con_m += 1

    return BenchSummary(
        cases=tuple(cases),
        elapsed_ms=elapsed_ms,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        unk_matched=unk_m,
        unk_total=unk_t,
        con_matched=con_m,
        con_total=con_t,
    )
