"""laglint — Exact Temporal Causality, Window Eviction, RevIN & Masked-NaN Conformance Prover.

Uses PEP 562 lazy attribute loading so importing `laglint.pytest_plugin` never eagerly
imports NumPy until a test actually requests a laglint fixture or public API symbol.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

_EXPORTS: dict[str, str] = {
    # types
    "AuditReport": "laglint.types",
    "AvailabilityRecord": "laglint.types",
    "CheckResult": "laglint.types",
    "FindingKind": "laglint.types",
    "LintFinding": "laglint.types",
    "PatchSpec": "laglint.types",
    "Severity": "laglint.types",
    "Verdict": "laglint.types",
    "aggregate_verdicts": "laglint.types",
    "dumps_strict_json": "laglint.types",
    "extract_real_array": "laglint.types",
    "safe_elements_close": "laglint.types",
    "validate_tolerance": "laglint.types",
    # causality
    "make_nonstationary_series": "laglint.causality",
    "verify_entity_isolation": "laglint.causality",
    "verify_point_in_time_ledger": "laglint.causality",
    "verify_streaming_truncation_parity": "laglint.causality",
    "verify_temporal_noninterference": "laglint.causality",
    # window
    "exact_rolling_corr_float": "laglint.window",
    "exact_rolling_mean_rational": "laglint.window",
    "exact_rolling_rank_pct_rational": "laglint.window",
    "exact_rolling_skew_float": "laglint.window",
    "exact_rolling_var_rational": "laglint.window",
    "verify_rolling_moments": "laglint.window",
    "verify_window_eviction": "laglint.window",
    # revin
    "reference_revin_forward": "laglint.revin",
    "reference_revin_inverse": "laglint.revin",
    "verify_affine_equivariance": "laglint.revin",
    "verify_dropped_prefix_isolation": "laglint.revin",
    "verify_masked_nan_isolation": "laglint.revin",
    "verify_revin_roundtrip": "laglint.revin",
    # linter
    "lint_path": "laglint.linter",
    "lint_source": "laglint.linter",
    # minimize
    "MinimizedLength": "laglint.minimize",
    "MinimizedWitness": "laglint.minimize",
    "ddmin_indices": "laglint.minimize",
    "emit_standalone_reproducer": "laglint.minimize",
    "minimize_series_length": "laglint.minimize",
    # report
    "render_html_report": "laglint.report",
    "render_sarif_from_lint": "laglint.report",
    "render_sarif_from_report": "laglint.report",
    "render_svg_bar_chart": "laglint.report",
    # bench
    "BenchCase": "laglint.bench",
    "BenchSummary": "laglint.bench",
    "run_bench": "laglint.bench",
}

__all__ = [
    "AuditReport",
    "AvailabilityRecord",
    "BenchCase",
    "BenchSummary",
    "CheckResult",
    "FindingKind",
    "LintFinding",
    "MinimizedLength",
    "MinimizedWitness",
    "PatchSpec",
    "Severity",
    "Verdict",
    "__version__",
    "aggregate_verdicts",
    "ddmin_indices",
    "dumps_strict_json",
    "emit_standalone_reproducer",
    "exact_rolling_corr_float",
    "exact_rolling_mean_rational",
    "exact_rolling_rank_pct_rational",
    "exact_rolling_skew_float",
    "exact_rolling_var_rational",
    "extract_real_array",
    "lint_path",
    "lint_source",
    "make_nonstationary_series",
    "minimize_series_length",
    "reference_revin_forward",
    "reference_revin_inverse",
    "render_html_report",
    "render_sarif_from_lint",
    "render_sarif_from_report",
    "render_svg_bar_chart",
    "run_bench",
    "safe_elements_close",
    "validate_tolerance",
    "verify_affine_equivariance",
    "verify_dropped_prefix_isolation",
    "verify_entity_isolation",
    "verify_masked_nan_isolation",
    "verify_point_in_time_ledger",
    "verify_revin_roundtrip",
    "verify_rolling_moments",
    "verify_streaming_truncation_parity",
    "verify_temporal_noninterference",
    "verify_window_eviction",
]

if TYPE_CHECKING:
    from laglint.bench import BenchCase, BenchSummary, run_bench
    from laglint.causality import (
        make_nonstationary_series,
        verify_entity_isolation,
        verify_point_in_time_ledger,
        verify_streaming_truncation_parity,
        verify_temporal_noninterference,
    )
    from laglint.linter import lint_path, lint_source
    from laglint.minimize import (
        MinimizedLength,
        MinimizedWitness,
        ddmin_indices,
        emit_standalone_reproducer,
        minimize_series_length,
    )
    from laglint.report import (
        render_html_report,
        render_sarif_from_lint,
        render_sarif_from_report,
        render_svg_bar_chart,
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
        LintFinding,
        PatchSpec,
        Severity,
        Verdict,
        aggregate_verdicts,
        dumps_strict_json,
        extract_real_array,
        safe_elements_close,
        validate_tolerance,
    )
    from laglint.window import (
        exact_rolling_corr_float,
        exact_rolling_mean_rational,
        exact_rolling_rank_pct_rational,
        exact_rolling_skew_float,
        exact_rolling_var_rational,
        verify_rolling_moments,
        verify_window_eviction,
    )


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module 'laglint' has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val
