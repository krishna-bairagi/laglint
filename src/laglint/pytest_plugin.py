"""Truly lazy pytest11 plugin exposing 6 zero-boilerplate laglint verification fixtures."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest


@pytest.fixture
def laglint_causality_prover() -> dict[str, Callable[..., Any]]:
    """Expose fixed-shape noninterference, streaming truncation, PIT ledger & entity isolation."""
    from laglint.causality import (
        verify_entity_isolation,
        verify_point_in_time_ledger,
        verify_streaming_truncation_parity,
        verify_temporal_noninterference,
    )

    return {
        "verify_noninterference": verify_temporal_noninterference,
        "verify_streaming": verify_streaming_truncation_parity,
        "verify_ledger": verify_point_in_time_ledger,
        "verify_entity_isolation": verify_entity_isolation,
    }


@pytest.fixture
def laglint_window_oracle() -> dict[str, Callable[..., Any]]:
    """Expose exact Fraction rolling moments & finite-window eviction memorylessness verifier."""
    from laglint.window import (
        exact_rolling_mean_rational,
        exact_rolling_var_rational,
        verify_rolling_moments,
        verify_window_eviction,
    )

    return {
        "exact_mean": exact_rolling_mean_rational,
        "exact_var": exact_rolling_var_rational,
        "verify_eviction": verify_window_eviction,
        "verify_moments": verify_rolling_moments,
    }


@pytest.fixture
def laglint_revin_prover() -> dict[str, Callable[..., Any]]:
    """Expose Aff+(1) equivariance, symmetric RevIN round-trip, masked-NaN & patch-drop provers."""
    from laglint.revin import (
        reference_revin_forward,
        reference_revin_inverse,
        verify_affine_equivariance,
        verify_dropped_prefix_isolation,
        verify_masked_nan_isolation,
        verify_revin_roundtrip,
    )

    return {
        "revin_forward": reference_revin_forward,
        "revin_inverse": reference_revin_inverse,
        "verify_affine": verify_affine_equivariance,
        "verify_roundtrip": verify_revin_roundtrip,
        "verify_masked_nan": verify_masked_nan_isolation,
        "verify_dropped_prefix": verify_dropped_prefix_isolation,
    }


@pytest.fixture
def laglint_linter() -> dict[str, Callable[..., Any]]:
    """Expose non-executing static AST temporal-leakage linter (LL000-LL007)."""
    from laglint.linter import lint_path, lint_source

    return {
        "lint_source": lint_source,
        "lint_path": lint_path,
    }


@pytest.fixture
def laglint_minimizer() -> dict[str, Callable[..., Any]]:
    """Expose fixpoint Zeller ddmin, series-length minimizer & standalone replay emitter."""
    from laglint.minimize import ddmin_indices, emit_standalone_reproducer, minimize_series_length

    return {
        "ddmin_indices": ddmin_indices,
        "minimize_length": minimize_series_length,
        "emit_reproducer": emit_standalone_reproducer,
    }


@pytest.fixture
def laglint_reporter() -> dict[str, Callable[..., Any]]:
    """Expose XSS-safe HTML/SVG and SARIF 2.1.0 report renderers."""
    from laglint.report import render_html_report, render_sarif_from_lint, render_sarif_from_report

    return {
        "render_html": render_html_report,
        "render_sarif_report": render_sarif_from_report,
        "render_sarif_lint": render_sarif_from_lint,
    }
