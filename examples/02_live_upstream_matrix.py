#!/usr/bin/env python3
"""Example 02: Live offline CPU audit matrices for installed `pandas` and `transformers` (zero weights)."""

from __future__ import annotations

from laglint.adapters import run_pandas_matrix, run_transformers_matrix


def main() -> None:
    for report in (run_pandas_matrix(), run_transformers_matrix()):
        print(f"=== {report.target} | Overall: {report.overall_verdict.value} ===")
        for chk in report.checks:
            print(f"  [{chk.verdict.value:15s}] {chk.check_id:33s} {chk.summary}")


if __name__ == "__main__":
    main()
