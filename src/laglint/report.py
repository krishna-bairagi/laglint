"""XSS-safe HTML (with finite inline SVG charts), SARIF 2.1.0, and strict RFC-8259 JSON reports."""

from __future__ import annotations

import html
import math
import numbers
from pathlib import Path
from typing import Any
from urllib.parse import quote

from laglint.types import (
    AuditReport,
    LintFinding,
    Severity,
    Verdict,
    __version__,
    dumps_strict_json,
)


def _verdict_color(verdict: Verdict) -> str:
    if verdict is Verdict.PROVEN:
        return "#16a34a"
    if verdict is Verdict.FALSIFIED:
        return "#dc2626"
    if verdict is Verdict.CONTRACT_BREACH:
        return "#d97706"
    return "#64748b"


def _sarif_level(severity: Severity, verdict: Verdict | None = None) -> str:
    if verdict is Verdict.UNKNOWN:
        return "note"
    if severity in (Severity.CRITICAL, Severity.HIGH):
        return "error"
    if severity is Severity.MEDIUM:
        return "warning"
    return "note"


def _safe_uri(path_or_target: str) -> str:
    p = Path(path_or_target)
    if p.is_absolute():
        return p.as_uri()
    return quote(path_or_target.replace("\\", "/"), safe="/:._-")


def render_svg_bar_chart(
    items: list[tuple[str, float, str]],
    *,
    title: str = "laglint Diagnostics",
    width: int = 680,
) -> str:
    """Render a deterministic, XSS-safe inline SVG horizontal bar chart (immune to NaN/Inf)."""
    if not items:
        return ""
    eff_w = max(int(width), 420)
    finite_vals = [
        abs(float(v))
        for _, v, _ in items
        if not isinstance(v, bool) and isinstance(v, (int, float, numbers.Real)) and math.isfinite(float(v))
    ]
    max_val = max(finite_vals, default=1.0)
    if not math.isfinite(max_val) or max_val <= 0.0:
        max_val = 1.0
    row_h = 28
    top_pad = 34
    height = top_pad + len(items) * row_h + 16
    label_w = 240
    bar_max_w = max(60, eff_w - label_w - 110)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {eff_w} {height}" '
        f'width="{eff_w}" height="{height}" role="img" aria-label="{html.escape(title, quote=True)}">',
        f'<rect x="0" y="0" width="{eff_w}" height="{height}" rx="8" fill="#0f172a"/>',
        f'<text x="16" y="22" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">'
        f"{html.escape(title)}</text>",
    ]
    for i, (label, val, color) in enumerate(items):
        y = top_pad + i * row_h
        is_fin = not isinstance(val, bool) and isinstance(val, (int, float, numbers.Real)) and math.isfinite(float(val))
        fval = float(val) if is_fin else float("nan")
        bar_w = max(2.0, (abs(fval) / max_val) * bar_max_w) if is_fin else 2.0
        val_txt = f"{fval:.4g}" if is_fin else "n/a"
        parts.append(
            f'<text x="16" y="{y + 17}" fill="#cbd5e1" font-family="ui-monospace,monospace" font-size="11">'
            f"{html.escape(label[:30])}</text>"
        )
        parts.append(
            f'<rect x="{label_w}" y="{y + 4}" width="{bar_w:.1f}" height="18" rx="3" fill="{html.escape(color, quote=True)}"/>'
        )
        parts.append(
            f'<text x="{label_w + bar_w + 8:.1f}" y="{y + 17}" fill="#f1f5f9" '
            f'font-family="ui-monospace,monospace" font-size="11">{html.escape(val_txt)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def render_html_report(report: AuditReport) -> str:
    """Render a standalone, XSS-safe HTML conformance report with inline SVG diagnostics."""
    overall = report.overall_verdict
    badge_color = _verdict_color(overall)

    svg_items: list[tuple[str, float, str]] = []
    for chk in report.checks:
        val = float("nan")
        for key in ("max_abs_diff", "abs_diff", "max_abs_err", "collapse_ratio", "poison_fraction", "violation_count"):
            raw = chk.metrics.get(key)
            if not isinstance(raw, bool) and isinstance(raw, (int, float, numbers.Real)) and math.isfinite(float(raw)):
                val = abs(float(raw))
                break
        svg_items.append((chk.check_id, val, _verdict_color(chk.verdict)))

    svg_block = render_svg_bar_chart(svg_items, title=f"laglint Diagnostics — {report.target}")

    rows_html: list[str] = []
    for chk in report.checks:
        color = _verdict_color(chk.verdict)
        metrics_json = html.escape(dumps_strict_json(chk.metrics, indent=None))
        rem = f"<br/><small>{html.escape(chk.remediation)}</small>" if chk.remediation else ""
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(chk.check_id)}</code></td>"
            f"<td>{html.escape(chk.name)}</td>"
            f'<td><span class="badge" style="background:{color}">{html.escape(chk.verdict.value)}</span></td>'
            f"<td><code>{html.escape(chk.kind.value)}</code></td>"
            f"<td>{html.escape(chk.summary)}{rem}</td>"
            f"<td><code>{metrics_json}</code></td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>laglint Audit — {html.escape(report.target)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#020617; color:#e2e8f0; margin:24px; }}
  h1 {{ margin:0 0 8px 0; font-size:22px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:4px; color:#fff; font-weight:700; font-size:12px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:18px; font-size:13px; }}
  th, td {{ border:1px solid #1e293b; padding:8px 10px; text-align:left; vertical-align:top; }}
  th {{ background:#0f172a; color:#94a3b8; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; color:#bae6fd; word-break:break-word; }}
  small {{ color:#94a3b8; }}
  .chart {{ margin:16px 0; }}
</style>
</head>
<body>
  <h1>laglint Conformance Report — {html.escape(report.target)}
    <span class="badge" style="background:{badge_color}">{html.escape(overall.value)}</span>
  </h1>
  <div class="chart">{svg_block}</div>
  <table>
    <thead>
      <tr><th>Check ID</th><th>Check</th><th>Verdict</th><th>Kind</th><th>Summary</th><th>Metrics</th></tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""


def render_sarif_from_report(report: AuditReport) -> str:
    """Emit SARIF 2.1.0 JSON using physicalLocation for real files and logicalLocations for logical targets."""
    results: list[dict[str, Any]] = []
    rules_seen: dict[str, dict[str, Any]] = {}
    is_real_file = Path(report.target).exists()
    for chk in report.checks:
        if chk.verdict is Verdict.PROVEN:
            continue
        rules_seen[chk.check_id] = {
            "id": chk.check_id,
            "name": chk.name,
            "shortDescription": {"text": chk.name},
            "help": {"text": chk.remediation or chk.summary},
        }
        loc: dict[str, Any]
        if is_real_file:
            loc = {
                "physicalLocation": {
                    "artifactLocation": {"uri": _safe_uri(report.target)},
                    "region": {"startLine": 1, "startColumn": 1},
                }
            }
        else:
            loc = {
                "logicalLocations": [
                    {"name": chk.check_id, "fullyQualifiedName": f"{report.target}::{chk.check_id}", "kind": "module"}
                ]
            }
        results.append(
            {
                "ruleId": chk.check_id,
                "level": _sarif_level(chk.severity, chk.verdict),
                "message": {"text": chk.summary},
                "locations": [loc],
                "properties": {
                    "verdict": chk.verdict.value,
                    "kind": chk.kind.value,
                    "metrics": chk.metrics,
                },
            }
        )
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "columnKind": "unicodeCodePoints",
                "tool": {
                    "driver": {
                        "name": "laglint",
                        "version": __version__,
                        "informationUri": "https://github.com/krishna-bairagi/laglint",
                        "rules": list(rules_seen.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return dumps_strict_json(sarif, indent=2)


def render_sarif_from_lint(findings: list[LintFinding]) -> str:
    """Emit SARIF 2.1.0 JSON for static AST linter findings (`columnKind: unicodeCodePoints`)."""
    rules_seen: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for f in findings:
        rules_seen[f.rule_id] = {
            "id": f.rule_id,
            "shortDescription": {"text": f.rule_id},
        }
        results.append(
            {
                "ruleId": f.rule_id,
                "level": _sarif_level(f.severity),
                "message": {"text": f.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": _safe_uri(f.path)},
                            "region": {
                                "startLine": max(1, f.line),
                                "startColumn": max(1, f.column + 1),
                            },
                        }
                    }
                ],
            }
        )
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "columnKind": "unicodeCodePoints",
                "tool": {
                    "driver": {
                        "name": "laglint-lint",
                        "version": __version__,
                        "informationUri": "https://github.com/krishna-bairagi/laglint",
                        "rules": list(rules_seen.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return dumps_strict_json(sarif, indent=2)
