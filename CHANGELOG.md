# Changelog

All notable changes to `laglint` are documented here.

## [0.1.0] - 2026-12-27

### Added
- **Law 1 (`laglint.causality`):** Fixed-shape temporal noninterference with parity-flipping & scale-aware future probes, streaming truncation parity, cross-entity isolation (`[A]`, `[A, B]`, `[B, A]`, `[A, C]`), and arbitrary-precision point-in-time availability ledger verification.
- **Law 2 (`laglint.window`):** Exact `fractions.Fraction` rolling oracles (`mean`, `var`, `skew`, `corr`, `rank_pct`) preserving `int64` precision above $2^{53}$ and dimensionless $10^{\pm 120}$ scaling, strict Cauchy–Schwarz / rank-bound enforcement, and buffer-snapshot finite-window eviction testing.
- **Laws 3–5 (`laglint.revin`):** Overflow-safe RevIN reference forward/inverse, positive-affine equivariance prover, span-anchored + `dtype`-ULP round-trip prover, asymmetric multi-slot masked-`NaN` isolation prover, and full uncovered-index (`PatchSpec`) patch-drop receptive-cone prover.
- **Non-Executing Static AST Linter (`laglint.linter`):** Rules `LL000`–`LL007` covering centered rolling, backward fills/shifts, bidirectional IIR/asof joins, `values * mask` IEEE-754 `NaN` multiplication, intra-function & cross-method RevIN scale clamping, `[..., -1]` / `[:, :, -1]` mask collapse, and pre-split `fit_transform`.
- **Minimization & Witness Replay (`laglint.minimize`):** Zeller `ddmin`, exact series-length minimizer, and zero-dependency `python3 -I -S -O` standalone witness generator.
- **Reporting, CLI & `pytest11` (`laglint.report`, `laglint.cli`, `laglint.pytest_plugin`):** XSS-safe HTML/SVG, SARIF 2.1.0 (`columnKind: unicodeCodePoints`), Typer CLI (zero `click` dependency), PEP 562 lazy `pytest11` fixtures, and 26-case `LagLintBench`.
- **Optional Live Offline CPU Adapters (`laglint.adapters`):** 6-row `pandas` matrix and 6-row `transformers` (TimesFM 2.5 + PatchTST) matrix.
