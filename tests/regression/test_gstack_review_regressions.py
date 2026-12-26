"""Adversarial regression suite locking in every P0 & critical P1 finding from gstack /review."""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

import laglint as ll
from laglint.cli import main as cli_main


def test_types_tolerances_verdicts_ledger_and_patch_spec() -> None:
    for bad in (np.bool_(True), True, float("nan"), float("inf"), -1e-9, 10**400):
        with pytest.raises((ValueError, TypeError)):
            ll.validate_tolerance(bad, "atol")

    assert ll.aggregate_verdicts([]) is ll.Verdict.UNKNOWN
    assert ll.aggregate_verdicts([ll.Verdict.PROVEN, ll.Verdict.UNKNOWN]) is ll.Verdict.UNKNOWN
    assert ll.aggregate_verdicts([ll.Verdict.PROVEN, ll.Verdict.CONTRACT_BREACH]) is ll.Verdict.CONTRACT_BREACH
    assert ll.aggregate_verdicts([ll.Verdict.FALSIFIED, ll.Verdict.CONTRACT_BREACH]) is ll.Verdict.FALSIFIED

    # Exact arbitrary-precision int timestamps (exceeds float64 2^53 mantissa!)
    t_pred = 2**53 + 2
    t_avail = 2**53 + 3
    res = ll.verify_point_in_time_ledger(
        [ll.AvailabilityRecord("e1", "ns_feature", event_time=t_pred - 10, available_time=t_avail, prediction_time=t_pred)]
    )
    assert res.verdict is ll.Verdict.FALSIFIED

    with pytest.raises(ValueError):
        ll.AvailabilityRecord("e1", "f", event_time=True, available_time=1, prediction_time=2).validate()

    # PatchSpec internal stride gap detection (context=7, patch=2, stride=4, drop_prefix=False -> patches [0,1],[4,5] -> uncovered [2,3,6])
    spec = ll.PatchSpec(context_length=7, patch_length=2, patch_stride=4, drop_prefix=False)
    assert spec.uncovered_indices() == [2, 3, 6]

    for bad_arr in (np.array([1 + 2j, 3 + 4j]), np.array([True, False]), np.array(["a", "b"])):
        arr_out, err = ll.extract_real_array(bad_arr, check_id="T", name="T", label="x")
        assert arr_out is None and err is not None and err.verdict is ll.Verdict.CONTRACT_BREACH


def test_window_exact_int64_extreme_scale_warmup_and_eviction_hardening() -> None:
    # 1. Exact int64 precision beyond 2^53 (float64 would collapse 2^53 and 2^53+1!)
    big_ints = np.array([2**53, 2**53 + 1], dtype=np.int64)
    assert ll.exact_rolling_var_rational(big_ints, window=2)[1] == Fraction(1, 2)

    # 2. Extreme magnitude 1e120 and 1e-120 dimensionless skew & corr without overflow/underflow
    hi = [1e120, 2e120, 4e120]
    lo = [1e-120, 2e-120, 4e-120]
    sk_hi = ll.exact_rolling_skew_float(hi, window=3)[2]
    sk_lo = ll.exact_rolling_skew_float(lo, window=3)[2]
    assert np.isfinite(sk_hi) and np.isfinite(sk_lo) and abs(sk_hi - sk_lo) < 1e-12
    assert abs(ll.exact_rolling_corr_float(hi, hi, window=2)[1] - 1.0) < 1e-12
    assert abs(ll.exact_rolling_corr_float(lo, lo, window=2)[1] - 1.0) < 1e-12

    # 3. Sub-float64 variance [0.0, 1e-200] MUST NOT be accepted as 0.0!
    sub = ll.verify_rolling_moments([float("nan"), 0.0], [0.0, 1e-200], window=2, metric="var", atol=0.0, rtol=1e-6)
    assert ll.aggregate_verdicts(c.verdict for c in sub) is ll.Verdict.FALSIFIED

    # 4. Bidirectional warmup/undefined NaN enforcement
    bad_warm = ll.verify_rolling_moments([0.0, 0.0, 1.0], [1.0, 2.0, 3.0], window=3, metric="var")
    assert ll.aggregate_verdicts(c.verdict for c in bad_warm) is ll.Verdict.FALSIFIED
    bad_zero_corr = ll.verify_rolling_moments([float("nan"), 1.0, 1.0], [5.0, 5.0, 5.0], window=2, metric="corr", y_values=[5.0, 5.0, 5.0])
    assert ll.aggregate_verdicts(c.verdict for c in bad_zero_corr) is ll.Verdict.FALSIFIED

    # 5. Strict Cauchy-Schwarz |corr| <= 1.0 and 0 < rank <= 1.0 bounds
    tiny_exceed = ll.verify_rolling_moments([float("nan"), 1.0 + 5e-10], [1.0, 2.0], window=2, metric="corr", y_values=[1.0, 2.0])
    assert ll.aggregate_verdicts(c.verdict for c in tiny_exceed) is ll.Verdict.FALSIFIED
    zero_rank = ll.verify_rolling_moments([float("nan"), 0.0], [1.0, 2.0], window=2, metric="rank_pct")
    assert ll.aggregate_verdicts(c.verdict for c in zero_rank) is ll.Verdict.FALSIFIED

    # 6. verify_window_eviction catches reused mutable buffer & multi-channel dilution & rejects magnitude=0
    shared = np.zeros(3, dtype=np.float64)

    def _reused_corrupted(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        # Silently corrupts t=2 when spike was at t=0, while reusing the same output buffer!
        if float(np.abs(x[0])) > 1e6:
            shared[:] = 0.0
        else:
            shared[:] = 0.5
        return shared

    assert ll.verify_window_eviction(_reused_corrupted, window=2).verdict is ll.Verdict.FALSIFIED

    def _diluted_multichannel(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        out = np.ones((x.size, 64), dtype=np.float64)
        if float(np.abs(x[0])) > 1e6:
            out[2, 0] = 0.0  # single channel corrupted among 64 at active window step t=2
        return out

    assert ll.verify_window_eviction(_diluted_multichannel, window=2).verdict is ll.Verdict.FALSIFIED

    with pytest.raises(ValueError):
        ll.verify_window_eviction(lambda x: x, window=2, evicted_magnitude=0.0)


def test_causality_probes_int64_overflow_nondeterminism_and_entity_isolation() -> None:
    seq = ll.make_nonstationary_series(12)

    # Empty probes rejected
    with pytest.raises(ValueError):
        ll.verify_temporal_noninterference(lambda x: x, seq, cutoff=6, future_probes=())

    # Parity-only leak caught by odd/fractional probes
    def _parity_leak(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        out = x.copy()
        out[0] += float(round(float(x[-1])) % 2)
        return out

    assert ll.verify_temporal_noninterference(_parity_leak, np.arange(12, dtype=np.float64), cutoff=6).verdict is ll.Verdict.FALSIFIED

    # Exact int64 2^53 vs 2^53+1 leak caught
    def _int64_leak(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        out = np.full(x.size, 2**53, dtype=np.int64)
        if float(x[-1]) != float(seq[-1]):
            out[0] = 2**53 + 1
        return out

    assert ll.verify_temporal_noninterference(_int64_leak, seq, cutoff=6).verdict is ll.Verdict.FALSIFIED

    # Scalar 0-D output returns CONTRACT_BREACH (never crashes with IndexError!)
    assert ll.verify_temporal_noninterference(lambda _x: np.array(1.0), seq, cutoff=6).verdict is ll.Verdict.CONTRACT_BREACH

    # Overflow-safe ±1e308 comparison does not raise
    huge = np.full(12, 1e308, dtype=np.float64)
    assert ll.verify_temporal_noninterference(lambda x: x.copy(), huge, cutoff=6).verdict is ll.Verdict.PROVEN

    # All-Inf baseline -> CONTRACT_BREACH; non-deterministic baseline -> UNKNOWN
    assert ll.verify_temporal_noninterference(lambda x: np.full_like(x, np.inf), seq, cutoff=6).verdict is ll.Verdict.CONTRACT_BREACH
    counter = {"n": 0}

    def _nondet(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        counter["n"] += 1
        return x + counter["n"]

    assert ll.verify_temporal_noninterference(_nondet, seq, cutoff=6).verdict is ll.Verdict.UNKNOWN

    # Entity isolation with aligned NaN warmup + partner C
    def _clean_entity_fn(entities: list[np.ndarray[Any, Any]]) -> list[np.ndarray[Any, Any]]:
        outs: list[np.ndarray[Any, Any]] = []
        for arr in entities:
            y = arr.copy()
            y[0] = np.nan
            outs.append(y)
        return outs

    iso = ll.verify_entity_isolation(_clean_entity_fn, seq, seq * 2.0, allow_aligned_nan=True)
    assert iso.verdict is ll.Verdict.PROVEN


def test_revin_overflow_roundtrip_offset_asymmetric_nan_and_stride_gap() -> None:
    # 1. reference_revin_forward handles [1e308, 1e308] cleanly and rejects eps <= 0
    z, mu, sc = ll.reference_revin_forward(np.array([1e308, 1e308], dtype=np.float64))
    assert np.all(np.isfinite(z)) and np.isfinite(mu) and np.isfinite(sc)
    with pytest.raises(ValueError):
        ll.reference_revin_forward(np.ones(4), eps=0.0)

    # 2. verify_affine_equivariance rejects identity transform and returns UNKNOWN on expected overflow
    with pytest.raises(ValueError):
        ll.verify_affine_equivariance(lambda x: x, np.ones(4), alpha=1.0, beta=0.0)
    ov = ll.verify_affine_equivariance(lambda x: x, np.full(4, 1e308), alpha=10.0, beta=0.0)
    assert ov.verdict is ll.Verdict.UNKNOWN

    # 3. verify_revin_roundtrip catches tiny 1e-4 offset on large-offset series AND passes clean float32
    assert ll.verify_revin_roundtrip(lambda x: x + 1e-4).verdict is ll.Verdict.FALSIFIED
    assert ll.verify_revin_roundtrip(lambda x: np.asarray(x, dtype=np.float32), dtype=np.float32).verdict is ll.Verdict.PROVEN

    # 4. Cancelling masked-slot leak `v[0] - v[1]` caught by asymmetric multi-slot probes!
    m = np.array([False, False, True, True, True, True], dtype=bool)
    cancelling_leak = ll.verify_masked_nan_isolation(
        lambda v, vm: np.array([float(v[0] - v[1]) + float(np.sum(np.where(vm, v, 0.0)))]),
        np.ones(6),
        m,
    )
    assert cancelling_leak.verdict is ll.Verdict.FALSIFIED

    # 5. PatchSpec stride gap + cancelling prefix leak + shape mismatch
    gap_spec = ll.PatchSpec(context_length=7, patch_length=2, patch_stride=4, drop_prefix=False)  # uncovered: [2, 3, 6]
    assert (
        ll.verify_dropped_prefix_isolation(
            lambda x: np.array([float(x[0] + x[2])]),  # index 2 is in stride gap!
            np.arange(7, dtype=np.float64),
            gap_spec,
        ).verdict
        is ll.Verdict.FALSIFIED
    )
    prefix_spec = ll.PatchSpec(context_length=10, patch_length=4, patch_stride=4)  # uncovered: [0, 1]
    assert (
        ll.verify_dropped_prefix_isolation(
            lambda x: np.array([float(x[0] - x[1]) + float(x[-1])]),  # cancels under uniform shift!
            np.arange(10, dtype=np.float64),
            prefix_spec,
        ).verdict
        is ll.Verdict.FALSIFIED
    )
    call_idx = {"n": 0}

    def _shape_shift(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        call_idx["n"] += 1
        return np.array([1.0]) if call_idx["n"] == 1 else np.array([1.0, 1.0])

    assert ll.verify_dropped_prefix_isolation(_shape_shift, np.arange(10, dtype=np.float64), prefix_spec).verdict is ll.Verdict.CONTRACT_BREACH


def test_bench_strict_check_id_and_missing_adapter_mutation_credibility() -> None:
    import laglint.bench as bmod

    # Wrong check_id MUST fail even if verdict matches!
    with patch.object(
        bmod,
        "verify_window_eviction",
        return_value=ll.CheckResult("LL_WRONG_ID", "bad", ll.Verdict.FALSIFIED, ll.FindingKind.DEFECT, ll.Severity.CRITICAL, "bad"),
    ):
        mut = bmod.run_bench()
        assert not mut.all_passed

    # Returning empty AuditReport MUST NOT silently coerce missing check to UNKNOWN!
    with patch.object(
        bmod.pandas_adapter,
        "run_pandas_matrix",
        return_value=ll.AuditReport(target="empty", checks=()),
    ):
        mut2 = bmod.run_bench()
        assert not mut2.all_passed


def test_minimize_bool_guard_exact_int_and_nan_serialization(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        ll.ddmin_indices(4, lambda _s: 1)  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError):
        ll.minimize_series_length(5, lambda _n: "yes")  # type: ignore[arg-type,return-value]

    with pytest.raises(ValueError):
        ll.emit_standalone_reproducer(title="bad", check_id="LL_W", values=[1.0, 2.0], window=1, observed_value=0.0, metric="var")
    with pytest.raises(ValueError):
        ll.emit_standalone_reproducer(title="bad", check_id="LL_W", values=[1.0], window=2, observed_value=0.0, metric="var")

    script = ll.emit_standalone_reproducer(
        title="Exact int64 & NaN witness",
        check_id="LL_WINDOW_MOMENT",
        values=[2**53, 2**53 + 1],
        window=2,
        observed_value=float("nan"),
        metric="var",
    )
    assert str(2**53 + 1) in script and 'float("nan")' in script
    f = tmp_path / "int64_repro.py"
    f.write_text(script, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-I", "-S", "-O", str(f)], capture_output=True, text=True)
    assert proc.returncode == 1
    assert "recomputed_exact = 0.5" in proc.stdout


def test_linter_hardening_all_edge_cases() -> None:
    # 1. Huge 400-digit negative int literal must NOT raise OverflowError!
    huge_neg = f"y = df.shift(-{'9' * 400})\n"
    assert [f.rule_id for f in ll.lint_source(huge_neg)] == ["LL002"]

    # 2. Positional rolling(3, None, True), list shift([1, -1]), .backfill(), sosfiltfilt, np.roll(x, -2)
    tricky = """
a = df.rolling(3, None, True).mean()
b = df.shift(periods=[1, -1])
c = df.backfill()
d = scipy.signal.sosfiltfilt(sos, x)
e = np.roll(x, -2)
f = values * mask.float()
values *= is_valid
g = patched_masks[:, :, -1]
"""
    rules = {f.rule_id for f in ll.lint_source(tricky)}
    assert {"LL001", "LL002", "LL003", "LL004", "LL006"}.issubset(rules)

    # 3. Cross-method class-level RevIN safe_scale check (LL005)
    cls_src = """
class RevIN:
    def _norm(self, x, scale):
        safe_scale = torch.where(scale < 1e-6, 1.0, scale)
        return x / safe_scale

    def _denorm(self, z, scale):
        return z * scale
"""
    assert "LL005" in {f.rule_id for f in ll.lint_source(cls_src)}

    # 4. Negative controls: NO false positives!
    clean = """
a = df.rolling(1, center=True).mean()
b = df.bfill(axis=1)
c = df.shift(-1, axis="columns")
d = index * padding_width
e = "foo,bar".split(",")
scaled = scaler.fit_transform(train_only)
"""
    assert ll.lint_source(clean) == []


def test_cli_ledger_exact_ints_iso8601_sarif_and_lazy_pytest_plugin(tmp_path: Path) -> None:
    # 1. CLI check-ledger preserves exact nanosecond ints > 2^53 AND parses ISO-8601
    ledger = tmp_path / "ledger.json"
    ledger.write_text(
        json.dumps(
            [
                {
                    "entity_id": "e1",
                    "feature_name": "ns_leak",
                    "event_time": 9007199254740990,
                    "available_time": 9007199254740993,
                    "prediction_time": 9007199254740992,
                }
            ]
        ),
        encoding="utf-8",
    )
    assert cli_main(["check-ledger", str(ledger)]) == 1

    iso_ledger = tmp_path / "iso.json"
    iso_ledger.write_text(
        json.dumps(
            [
                {
                    "entity_id": "e1",
                    "feature_name": "known_forecast",
                    "event_time": "2026-06-02T00:00:00Z",
                    "available_time": "2026-06-01T09:00:00Z",
                    "prediction_time": "2026-06-01T12:00:00Z",
                }
            ]
        ),
        encoding="utf-8",
    )
    assert cli_main(["check-ledger", str(iso_ledger)]) == 0

    bad_ledger = tmp_path / "bad.json"
    bad_ledger.write_text(json.dumps([{"entity_id": "e1", "feature_name": "f", "event_time": True, "available_time": 1, "prediction_time": 2}]), encoding="utf-8")
    assert cli_main(["check-ledger", str(bad_ledger)]) == 4

    # 2. SARIF lint uses columnKind=unicodeCodePoints
    sarif = json.loads(ll.render_sarif_from_lint(ll.lint_source("y = df.bfill()\n", path="a.py")))
    assert sarif["runs"][0]["columnKind"] == "unicodeCodePoints"

    # 3. PEP 562 lazy import: importing laglint.pytest_plugin MUST NOT eagerly import numpy!
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, laglint.pytest_plugin; assert 'numpy' not in sys.modules, 'numpy eagerly imported!'"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
