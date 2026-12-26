"""Typer CLI for laglint (zero `click` import; strict non-colliding exit codes 0/1/2/3/4)."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import typer

from laglint.adapters.pandas_adapter import run_pandas_matrix
from laglint.adapters.transformers_adapter import run_transformers_matrix
from laglint.bench import run_bench
from laglint.causality import verify_point_in_time_ledger
from laglint.linter import lint_path
from laglint.report import render_html_report, render_sarif_from_lint, render_sarif_from_report
from laglint.revin import verify_revin_roundtrip
from laglint.types import (
    AuditReport,
    AvailabilityRecord,
    Verdict,
    __version__,
    dumps_strict_json,
)
from laglint.window import verify_rolling_moments

app = typer.Typer(
    name="laglint",
    help="Exact temporal causality, rolling-window eviction, RevIN affine-group & masked-NaN conformance prover.",
    add_completion=False,
)


def _exit_code_for_verdict(verdict: Verdict) -> int:
    if verdict is Verdict.PROVEN:
        return 0
    if verdict is Verdict.FALSIFIED:
        return 1
    if verdict is Verdict.CONTRACT_BREACH:
        return 2
    return 3


def _write_text_or_exit4(path: Path, content: str) -> None:
    try:
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        typer.echo(f"I/O error writing {path}: {exc}", err=True)
        raise typer.Exit(code=4) from exc


def _parse_timestamp_exact(val: Any, field_name: str) -> int | float:
    """Preserve exact JSON integers (e.g. nanoseconds > 2^53) AND support ISO-8601 strings; reject bools."""
    if isinstance(val, bool):
        raise ValueError(f"{field_name} cannot be a boolean: {val!r}")
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return val
    if isinstance(val, str):
        dt = datetime.fromisoformat(val)
        return dt.timestamp()
    raise ValueError(f"{field_name} must be int, float, or ISO-8601 string, got {type(val).__name__}")


@app.command()
def demo(
    json_out: bool = typer.Option(False, "--json", help="Emit strict RFC-8259 JSON summary."),
) -> None:
    """Run a fast (<50ms) zero-weight synthetic witness showcase (always exits 0)."""
    skew_checks = verify_rolling_moments(
        np.array([np.nan, np.nan, 549.3667015, -1.7320508]),
        [999_999, 1_000_000, 1_000_001, 0],
        window=3,
        metric="skew",
    )

    def _asym_revin(x: np.ndarray[tuple[int, ...], np.dtype[np.float64]]) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        xf = np.asarray(x, dtype=np.float64)
        mu = float(np.mean(xf))
        raw_sigma = float(np.std(xf))
        safe_scale = 1.0 if raw_sigma < 1e-6 else raw_sigma
        return np.asarray(((xf - mu) / safe_scale) * raw_sigma + mu, dtype=np.float64)

    revin_chk = verify_revin_roundtrip(_asym_revin)

    report = AuditReport(target="laglint-demo-synthetic", checks=(*skew_checks, revin_chk))
    if json_out:
        typer.echo(report.to_json())
        raise typer.Exit(code=0)

    typer.echo(f"laglint v{__version__} — Temporal Causality, Window Eviction & RevIN Conformance Prover")
    typer.echo("=" * 78)
    typer.echo("Synthetic witness showcase (exits 0; run `audit-pandas` / `audit-transformers` for live libraries):")
    for chk in report.checks:
        typer.echo(f"  [{chk.verdict.value:15s}] {chk.check_id:24s} {chk.summary}")
    raise typer.Exit(code=0)


@app.command()
def bench(
    json_out: bool = typer.Option(False, "--json", help="Emit strict JSON report."),
    html_file: Path | None = typer.Option(None, "--html", help="Write XSS-safe HTML report with inline SVG."),
    sarif_file: Path | None = typer.Option(None, "--sarif", help="Write SARIF 2.1.0 report."),
) -> None:
    """Run the 26-case LagLintBench verification suite (`python -O` safe)."""
    summary = run_bench()
    report = summary.to_audit_report()
    if html_file is not None:
        _write_text_or_exit4(html_file, render_html_report(report))
    if sarif_file is not None:
        _write_text_or_exit4(sarif_file, render_sarif_from_report(report))
    if json_out:
        typer.echo(report.to_json())
    else:
        typer.echo(
            f"LagLintBench: {summary.passed_count}/{summary.total_count} PASSED in {summary.elapsed_ms:.2f} ms "
            f"(TP={summary.tp} FP={summary.fp} TN={summary.tn} FN={summary.fn} "
            f"UNK={summary.unk_matched}/{summary.unk_total} CON={summary.con_matched}/{summary.con_total})"
        )
        for c in summary.cases:
            mark = "PASS" if c.passed else "FAIL"
            obs_str = c.observed.value if c.observed is not None else "MISSING"
            typer.echo(
                f"  [{mark}] {c.case_id:33s} check={c.required_check_id:28s} "
                f"expected={c.expected.value:15s} observed={obs_str:15s}"
            )
    raise typer.Exit(code=0 if summary.all_passed else 1)


@app.command("check-ledger")
def check_ledger_cmd(
    ledger_path: Path = typer.Argument(..., help="Path to a JSON point-in-time availability ledger."),
    json_out: bool = typer.Option(False, "--json", help="Emit strict JSON report."),
) -> None:
    """Verify a JSON list of point-in-time records against `available_time <= prediction_time`."""
    if not ledger_path.is_file():
        typer.echo(f"File not found: {ledger_path}", err=True)
        raise typer.Exit(code=4)
    try:
        raw = json.loads(ledger_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("Ledger JSON must be a list of record objects")
        records: list[AvailabilityRecord] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValueError(f"Record {idx} must be a JSON object")
            eid = item.get("entity_id")
            fname = item.get("feature_name")
            if not isinstance(eid, str) or not eid:
                raise ValueError(f"Record {idx}: entity_id must be a non-empty string")
            if not isinstance(fname, str) or not fname:
                raise ValueError(f"Record {idx}: feature_name must be a non-empty string")
            records.append(
                AvailabilityRecord(
                    entity_id=eid,
                    feature_name=fname,
                    event_time=_parse_timestamp_exact(item["event_time"], "event_time"),
                    available_time=_parse_timestamp_exact(item["available_time"], "available_time"),
                    prediction_time=_parse_timestamp_exact(item["prediction_time"], "prediction_time"),
                )
            )
        chk = verify_point_in_time_ledger(records)
    except Exception as exc:
        typer.echo(f"Error reading ledger: {exc}", err=True)
        raise typer.Exit(code=4) from exc

    report = AuditReport(target=str(ledger_path), checks=(chk,))
    if json_out:
        typer.echo(report.to_json())
    else:
        typer.echo(f"[{chk.verdict.value}] {chk.summary}")
    raise typer.Exit(code=_exit_code_for_verdict(report.overall_verdict))


@app.command()
def lint(
    target: Path = typer.Argument(..., help="Python file or directory to statically lint (never executed)."),
    json_out: bool = typer.Option(False, "--json", help="Emit strict JSON findings."),
    sarif_file: Path | None = typer.Option(None, "--sarif", help="Write SARIF 2.1.0 output to file."),
) -> None:
    """Statically lint Python time-series code for LL000-LL007 leakage hazards without executing it."""
    try:
        findings = lint_path(target)
    except (FileNotFoundError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=4) from exc

    if sarif_file is not None:
        _write_text_or_exit4(sarif_file, render_sarif_from_lint(findings))
    if json_out:
        typer.echo(dumps_strict_json({"target": str(target), "findings": [f.to_dict() for f in findings]}))
    else:
        if not findings:
            typer.echo(f"laglint lint: 0 findings in {target}")
        else:
            for f in findings:
                typer.echo(f"{f.path}:{f.line}:{f.column + 1}: {f.rule_id} [{f.severity.value}] {f.message}")
    raise typer.Exit(code=1 if findings else 0)


@app.command("audit-pandas")
def audit_pandas_cmd(
    json_out: bool = typer.Option(False, "--json", help="Emit strict JSON report."),
    html_file: Path | None = typer.Option(None, "--html", help="Write HTML report."),
    sarif_file: Path | None = typer.Option(None, "--sarif", help="Write SARIF 2.1.0 report."),
) -> None:
    """Run the 6-row live offline CPU audit matrix against installed `pandas`."""
    report = run_pandas_matrix()
    if html_file is not None:
        _write_text_or_exit4(html_file, render_html_report(report))
    if sarif_file is not None:
        _write_text_or_exit4(sarif_file, render_sarif_from_report(report))
    if json_out:
        typer.echo(report.to_json())
    else:
        typer.echo(f"laglint live matrix ({report.target}) — overall: {report.overall_verdict.value}")
        for c in report.checks:
            typer.echo(f"  [{c.verdict.value:15s}] {c.check_id:33s} {c.summary}")
    raise typer.Exit(code=_exit_code_for_verdict(report.overall_verdict))


@app.command("audit-transformers")
def audit_transformers_cmd(
    json_out: bool = typer.Option(False, "--json", help="Emit strict JSON report."),
    html_file: Path | None = typer.Option(None, "--html", help="Write HTML report."),
    sarif_file: Path | None = typer.Option(None, "--sarif", help="Write SARIF 2.1.0 report."),
) -> None:
    """Run the 6-row live offline CPU audit matrix against installed `transformers` time-series models."""
    report = run_transformers_matrix()
    if html_file is not None:
        _write_text_or_exit4(html_file, render_html_report(report))
    if sarif_file is not None:
        _write_text_or_exit4(sarif_file, render_sarif_from_report(report))
    if json_out:
        typer.echo(report.to_json())
    else:
        typer.echo(f"laglint live matrix ({report.target}) — overall: {report.overall_verdict.value}")
        for c in report.checks:
            typer.echo(f"  [{c.verdict.value:15s}] {c.check_id:33s} {c.summary}")
    raise typer.Exit(code=_exit_code_for_verdict(report.overall_verdict))


def main(args: list[str] | None = None) -> int:
    """Entrypoint mapping CLI usage errors and uncaught I/O errors cleanly to exit code 4."""
    try:
        res = app(args=args, standalone_mode=False)
        return int(res) if isinstance(res, int) else 0
    except typer.Exit as exc:
        return int(exc.exit_code)
    except SystemExit as exc:
        code = exc.code
        return 0 if code in (0, None) else 4
    except Exception as exc:
        show_fn = getattr(exc, "show", None)
        if callable(show_fn):
            show_fn()
            return 4
        exit_code = getattr(exc, "exit_code", None)
        if isinstance(exit_code, int):
            return exit_code
        typer.echo(f"Internal CLI error: {type(exc).__name__}: {exc}", err=True)
        return 4


if __name__ == "__main__":
    sys.exit(main())
