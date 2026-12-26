"""Comprehensive unit, property, linter, minimizer, report, CLI & pytest11 tests for laglint."""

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


def test_exact_rational_moments_immune_to_catastrophic_cancellation() -> None:
    # Exact variance of [10^9, 1, 2] over window=2 MUST be exact Fraction(1, 2) = 0.5!
    rv = ll.exact_rolling_var_rational([10**9, 1, 2], window=2)
    assert rv[0] is None
    assert rv[2] == Fraction(1, 2)

    # Exact skewness of symmetric [999999, 1000000, 1000001] MUST be identically 0.0!
    sk = ll.exact_rolling_skew_float([999_999, 1_000_000, 1_000_001, 0], window=3)
    assert sk[2] == 0.0

    # Exact self-correlation of [10^10 + 1, 10^10 + 2] MUST be identically 1.0!
    cr = ll.exact_rolling_corr_float([10**10 + 1, 10**10 + 2], [10**10 + 1, 10**10 + 2], window=2)
    assert cr[1] == 1.0

    # Exact rolling percentile rank strictly inside (0, 1]
    rk = ll.exact_rolling_rank_pct_rational([1, 2, 3, 4], window=3, min_periods=1)
    assert all(v is not None and Fraction(0) < v <= Fraction(1) for v in rk)


def test_temporal_noninterference_catches_leak_and_passes_causal_ema() -> None:
    seq = ll.make_nonstationary_series(20)

    def _ema(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        out = np.empty_like(x)
        out[0] = x[0]
        for i in range(1, x.size):
            out[i] = 0.25 * x[i] + 0.75 * out[i - 1]
        return out

    assert ll.verify_temporal_noninterference(_ema, seq, cutoff=10).verdict is ll.Verdict.PROVEN
    assert ll.verify_temporal_noninterference(lambda x: np.roll(x, -1), seq, cutoff=10).verdict is ll.Verdict.FALSIFIED

    # All-NaN prefix cannot vacuously prove causality!
    assert ll.verify_temporal_noninterference(lambda x: np.full_like(x, np.nan), seq, cutoff=10).verdict is ll.Verdict.UNKNOWN


def test_pit_ledger_allows_future_known_covariate_and_catches_restatement() -> None:
    ok = ll.verify_point_in_time_ledger(
        [
            ll.AvailabilityRecord("e1", "forecast_temp", event_time=20.0, available_time=9.0, prediction_time=10.0),
        ]
    )
    assert ok.verdict is ll.Verdict.PROVEN and ok.metrics["future_known_valid"] == 1

    bad = ll.verify_point_in_time_ledger(
        [
            ll.AvailabilityRecord("e1", "restated_rev", event_time=8.0, available_time=12.0, prediction_time=10.0),
        ]
    )
    assert bad.verdict is ll.Verdict.FALSIFIED and bad.metrics["violation_count"] == 1


def test_revin_roundtrip_and_masked_nan_and_patch_drop() -> None:
    def _clean_rt(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        z, mu, sc = ll.reference_revin_forward(x)
        return ll.reference_revin_inverse(z, mu, sc)

    assert ll.verify_revin_roundtrip(_clean_rt).verdict is ll.Verdict.PROVEN

    def _asym_rt(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        mu = float(np.mean(x))
        raw_sigma = float(np.std(x))
        safe = 1.0 if raw_sigma < 1e-6 else raw_sigma
        return ((x - mu) / safe) * raw_sigma + mu

    bad_rt = ll.verify_revin_roundtrip(_asym_rt)
    assert bad_rt.verdict is ll.Verdict.FALSIFIED
    assert bad_rt.metrics["failed_regime"] == "sub_tolerance_tiny_var"

    # Masked NaN isolation
    m = np.ones(12, dtype=bool)
    m[0] = False
    assert ll.verify_masked_nan_isolation(lambda v, vm: np.array([float(np.sum(v * vm))]), np.ones(12), m).verdict is ll.Verdict.FALSIFIED
    assert ll.verify_masked_nan_isolation(lambda v, vm: np.array([float(np.sum(np.where(vm, v, 0.0)))]), np.ones(12), m).verdict is ll.Verdict.PROVEN

    # Invalid tolerances raise immediately
    with pytest.raises(ValueError):
        ll.verify_affine_equivariance(lambda x: x, np.ones(4), atol=float("nan"))


def test_linter_all_ll_rules_plus_negative_corpus_and_dot_path(tmp_path: Path) -> None:
    buggy = '''
def bad_pipeline(df, x):
    a = df.rolling(3, center=True).mean()
    b = df.bfill()
    c = df.shift(-1)
    d = pd.merge_asof(df, df, direction="nearest")
    e = scipy.signal.filtfilt(b, a, x)
    scaled = scaler.fit_transform(df)
    train, test = temporal_split(scaled)
    return a, b, c, d, e, train, test

def _revin_bad(new_values, is_valid, scale):
    masked = new_values * is_valid
    safe_scale = torch.where(scale < 1e-6, 1.0, scale)
    patch_padding = patched_masks_bool[..., -1]
    return masked * scale, safe_scale, patch_padding
'''
    rules = {f.rule_id for f in ll.lint_source(buggy)}
    assert {"LL001", "LL002", "LL003", "LL004", "LL005", "LL006", "LL007"}.issubset(rules)

    # Clean causal code -> 0 findings!
    clean = '''
def clean_pipeline(df):
    a = df.rolling(3, center=False).mean()
    b = df.ffill()
    c = df.shift(1)
    d = pd.merge_asof(df, df, direction="backward")
    train, test = temporal_split(df)
    s_train = scaler.fit_transform(train)
    return a, b, c, d, s_train
'''
    assert ll.lint_source(clean) == []

    # Dot-prefixed directory path MUST NOT skip files!
    dot_dir = tmp_path / ".work" / "ts"
    dot_dir.mkdir(parents=True)
    (dot_dir / "leak.py").write_text("y = df.bfill()\n", encoding="utf-8")
    assert [f.rule_id for f in ll.lint_path(dot_dir)] == ["LL002"]

    # SyntaxError yields LL000 cleanly
    assert [f.rule_id for f in ll.lint_source("def bad(:\n  pass")] == ["LL000"]


def test_ddmin_exact_length_minimizer_and_isolated_reproducer(tmp_path: Path) -> None:
    # min_size=0 terminates immediately!
    r0 = ll.ddmin_indices(1, lambda _s: True, min_size=0)
    assert r0.minimal_indices == () and r0.reproduced is True
    r2 = ll.ddmin_indices(8, lambda s: (1 in s and 5 in s))
    assert r2.minimal_indices == (1, 5) and r2.is_1_minimal is True

    # Non-monotonic sparse predicate {7, 50} finds exact global minimum 7 in exact mode!
    lm = ll.minimize_series_length(50, lambda n: n in {7, 50}, min_length=2, mode="exact")
    assert lm.minimal_length == 7 and lm.minimum_proven is True

    # Standalone reproducer runs under `python3 -I -S -O`, resists quote/brace injection, and recomputes exact 0.5!
    script = ll.emit_standalone_reproducer(
        title='Evicted "1e9" {brace} outlier',
        check_id="LL_WINDOW_EVICTION",
        values=[10**9, 1, 2],
        window=2,
        observed_value=0.0,
        metric="var",
    )
    f = tmp_path / "repro.py"
    f.write_text(script, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-I", "-S", "-O", str(f)], capture_output=True, text=True)
    assert proc.returncode == 1
    assert "recomputed_exact = 0.5" in proc.stdout
    assert "STATUS: FALSIFIED" in proc.stdout


def test_bench_26_cases_mutation_credibility_reports_and_cli(tmp_path: Path) -> None:
    summary = ll.run_bench()
    assert summary.all_passed and summary.passed_count == 26 and summary.total_count == 26
    assert summary.tp == 14 and summary.fp == 0 and summary.tn == 6 and summary.fn == 0
    assert summary.unk_matched == 4 and summary.con_matched == 2

    # Mutation credibility: breaking verify_window_eviction MUST fail LagLintBench!
    import laglint.bench as bmod

    with patch.object(
        bmod,
        "verify_window_eviction",
        return_value=ll.CheckResult("LL_WINDOW_EVICTION", "fake", ll.Verdict.PROVEN, ll.FindingKind.CLEAN, ll.Severity.INFO, "fake"),
    ):
        mut = bmod.run_bench()
        assert not mut.all_passed

    # XSS-safe HTML + SARIF with locations + np.longdouble strict JSON
    rep = ll.AuditReport(
        target="<script>alert(1)</script>",
        checks=(
            ll.CheckResult(
                "LL_XSS",
                "xss",
                ll.Verdict.FALSIFIED,
                ll.FindingKind.DEFECT,
                ll.Severity.HIGH,
                "leak <img src=x>",
                metrics={"ld": np.longdouble(2.5), "nan": float("nan")},
            ),
        ),
    )
    parsed = json.loads(rep.to_json())
    assert parsed["checks"][0]["metrics"]["ld"] == 2.5
    assert parsed["checks"][0]["metrics"]["nan"] == "NaN"
    html_out = ll.render_html_report(rep)
    assert "<script>alert(1)</script>" not in html_out and "<svg " in html_out
    sarif = json.loads(ll.render_sarif_from_report(rep))
    assert sarif["runs"][0]["results"][0]["locations"][0]["logicalLocations"][0]["name"] == "LL_XSS"
    real_file = tmp_path / "pipeline.py"
    real_file.write_text("x = 1\n", encoding="utf-8")
    file_rep = ll.AuditReport(target=str(real_file), checks=rep.checks)
    file_sarif = json.loads(ll.render_sarif_from_report(file_rep))
    assert file_sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == real_file.resolve().as_uri()

    # CLI exit codes: 0 for demo/bench, 4 for usage error & I/O error
    assert cli_main(["demo", "--json"]) == 0
    assert cli_main(["bench", "--html", str(tmp_path / "b.html"), "--sarif", str(tmp_path / "b.sarif")]) == 0
    assert cli_main(["check-ledger"]) == 4
    assert cli_main(["bench", "--html", str(tmp_path / "no_dir" / "x.html")]) == 4


def test_pytest11_lazy_fixtures(
    laglint_causality_prover: dict[str, Any],
    laglint_window_oracle: dict[str, Any],
    laglint_revin_prover: dict[str, Any],
    laglint_linter: dict[str, Any],
    laglint_minimizer: dict[str, Any],
    laglint_reporter: dict[str, Any],
) -> None:
    assert laglint_window_oracle["exact_var"]([10**9, 1, 2], 2)[2] == Fraction(1, 2)
    assert laglint_linter["lint_source"]("x = 1") == []
    assert laglint_minimizer["ddmin_indices"](3, lambda s: 2 in s).minimal_indices == (2,)
    assert "verify_noninterference" in laglint_causality_prover
    assert "verify_roundtrip" in laglint_revin_prover
    assert "render_html" in laglint_reporter
