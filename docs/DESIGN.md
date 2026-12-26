# laglint Architecture & Design

## Module Map

```text
src/laglint/
├── __init__.py          # PEP 562 lazy public API (__getattr__) — zero eager NumPy import!
├── types.py             # Verdict lattice, AvailabilityRecord, PatchSpec, overflow-safe closeness, strict JSON
├── causality.py         # Law 1: Noninterference, Streaming Truncation, Entity Isolation, PIT Ledger
├── window.py            # Law 2: Exact Fraction rolling moments (mean/var/skew/corr/rank_pct) & Eviction
├── revin.py             # Laws 3–5: Overflow-safe RevIN oracle, Affine Equivariance, Round-Trip, Masked-NaN, Patch-Drop
├── linter.py            # Non-executing AST linter (LL000–LL007)
├── minimize.py          # Zeller ddmin, exact length minimizer, `python3 -I -S -O` standalone witness generator
├── report.py            # XSS-safe HTML + inline SVG diagnostics & SARIF 2.1.0 (`columnKind: unicodeCodePoints`)
├── bench.py             # 26-case LagLintBench (`-O` safe, strict `(check_id, verdict)` matching)
├── cli.py               # Typer CLI (zero `click` import; works cleanly with typer>=0.12 including 0.30+)
├── pytest_plugin.py     # Auto-registered `pytest11` plugin with 6 lazy fixtures
└── adapters/
    ├── pandas_adapter.py        # Optional live offline CPU matrix for `pandas` (6 rows)
    └── transformers_adapter.py  # Optional live offline CPU matrix for `transformers` TimesFM 2.5 & PatchTST (6 rows)
```

## Key Design Decisions

1. **Exact Rational Oracles Without Precision Loss or Overflow**
   - `window.py` converts native `int` / `np.integer` inputs directly via `Fraction(int(v))` (preserving `2**53` vs `2**53 + 1`), and finite floats via `Fraction.from_float(float(v))`.
   - For higher-order dimensionless moments (`skew`, `corr`), centered deviations are normalized by `max(|d_i|)` in exact rational arithmetic before squaring/cubing, preventing intermediate `1e±360` float overflow/underflow while maintaining exact mathematical invariants.

2. **Overflow-Safe Elementwise Closeness**
   - `safe_elements_close` scales down elements with `max(|a|, |b|) > 1e150` prior to subtraction, preventing IEEE-754 `inf <= inf` false proofs at `±1e308`.
   - For integer arrays with `atol == 0` and `rtol == 0`, comparison uses exact integer equality.

3. **Non-Executing Static AST Rules (`LL000`–`LL007`)**
   - `LL000`: Syntax error during AST parse.
   - `LL001`: Centered rolling window `rolling(..., center=True)` (supports positional arg #2; suppresses `window=1` and `axis=1` / `axis="columns"`).
   - `LL002`: Backward fill (`.bfill()`, `.backfill()`, `.fillna(method="bfill"|"backfill")`), negative `.shift(-k)` (including list periods `[1, -1]`), and negative `np.roll(x, -k)`.
   - `LL003`: Zero-phase bidirectional IIR filtering (`filtfilt`, `sosfiltfilt`) and non-causal `merge_asof(..., direction="forward"|"nearest")`.
   - `LL004`: Direct `values * mask` multiplication (unwrapping `.float()`, `.astype(...)`, subscripts, and `*=`) that triggers IEEE-754 `NaN * 0.0 = NaN` poisoning; token-based matching avoids single-character substring false positives.
   - `LL005`: Asymmetric RevIN scale clamping (`where`/`clamp` in forward, raw `* scale` in denormalization), analyzed both intra-function and cross-method within a class.
   - `LL006`: Patch mask reduction via `[..., -1]` or `[:, :, -1]` dropping earlier steps in the patch.
   - `LL007`: Global `.fit_transform()` preceding an allowlisted dataset split in `(line, col)` source order.

4. **PEP 562 Lazy Plugin Loading**
   - `laglint.__init__` uses PEP 562 `__getattr__` so `pytest`'s `pytest11` entry-point discovery imports `laglint.pytest_plugin` with zero NumPy overhead until a test actually requests a `laglint_*` fixture.

5. **Zero-Dependency Standalone Witness Replay**
   - `emit_standalone_reproducer` serializes exact integers and `float("nan")`/`float("inf")` literals safely into a pure-stdlib Python script using `fractions.Fraction`, verified under `python3 -I -S -O` (isolated, no site-packages, assertions stripped).
