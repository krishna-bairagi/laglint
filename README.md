# laglint

[![CI](https://github.com/krishna-bairagi/laglint/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/laglint/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**Exact temporal causality, point-in-time noninterference, rolling-window eviction, RevIN affine-group, and masked-`NaN` conformance prover for time-series and forecasting pipelines.**

`laglint` proves—or emits minimal, standalone, exact-arithmetic falsification witnesses for—five mathematical invariants that silently corrupt financial backtests, feature stores, and neural time-series foundation models (`pandas`, `TimesFM 2.5`, `PatchTST`, and custom PyTorch/NumPy pipelines):

1. **Filtration Causality & Temporal Noninterference** — Perturbing future inputs $t > c$ must never change historical outputs $y_{\le c}$; appending future rows must never alter historical features; cross-entity batching must never leak between entities; point-in-time feature ledgers must enforce $t_{\text{available}} \le t_{\text{prediction}}$ (even at nanosecond `int64` resolution beyond $2^{53}$).
2. **Exact Rational Rolling Moments & Finite-Window Eviction** — Compares floating-point rolling `mean`, `var`, `skew`, `corr`, and `rank_pct` against exact `fractions.Fraction` oracles (immune to catastrophic cancellation, scale blowup at $10^{\pm 120}$, and `int64` loss above $2^{53}$) and enforces strict Cauchy–Schwarz $|r| \le 1$ and rank bounds $0 < p \le 1$.
3. **RevIN Positive-Affine Equivariance & Round-Trip Bijectivity** — Proves $F(\alpha x + \beta) = \alpha F(x) + \beta$ for $\alpha > 0$ and symmetric `denorm(norm(x)) = x` across normal, constant, and sub-tolerance ($\sigma < \varepsilon$) regimes where asymmetric forward-clamp / raw-denorm collapses signal amplitudes by $> 10^6\times$.
4. **Masked-`NaN` Isolation** — Catches classic IEEE-754 `NaN * 0.0 = NaN` poisoning when masked-out slots contain `NaN` (using asymmetric multi-slot probes so cancelling leaks like `x[0] - x[1]` cannot hide).
5. **Patch-Drop Receptive-Cone Isolation** — Computes the exact uncovered index set of any `PatchSpec(context_length, patch_length, patch_stride, drop_prefix)` (prefix drops, suffix drops, and internal stride gaps) and proves that mutating uncovered indices leaves outputs bit-invariant.

Zero GPU, zero pretrained weights, pure-Python + NumPy base wheel (`numpy` + `typer`), strict `mypy --strict`, PEP 562 lazy `pytest11` plugin (importing `laglint.pytest_plugin` never eagerly loads NumPy), and `<10 ms` self-verifying 26-case benchmark (`LagLintBench`).

---

## Live Empirical Findings (12/12 Verified Offline on CPU, Public APIs Only)

Every defect below reproduces deterministically on CPU with zero downloaded weights via `laglint audit-pandas` and `laglint audit-transformers`:

### `pandas==2.3.3` Live Matrix (`laglint audit-pandas`)

| Row | Target Operation | Law | Verdict | Measured Evidence |
| :--- | :--- | :--- | :--- | :--- |
| `PD_01` | `Series.rolling(3).skew()` | Streaming Truncation Parity | **FALSIFIED** | Appending 1 future observation drifted historical index 2 by **`549.367`** (exact skew = `0`) |
| `PD_02` | `Series.rolling(2).var()` | Finite-Window Eviction | **FALSIFIED** | Evicted `1e9` outlier at `t=0` wiped active window `[1, 2]` variance from **`0.5` -> `0.0`** |
| `PD_03` | `Series.rolling(2).corr(s)` | Cauchy–Schwarz & Exact Oracle | **FALSIFIED** | Self-correlation returned **`-65536.0`** vs exact **`1.0`** (`max_abs_err = 65537.0`) |
| `PD_04` | `Series.rolling(3, center=True).rank(pct=True)` | Probability Bound `(0, 1]` | **FALSIFIED** | Centered percentile rank returned **`1.5`** (`150% > 1.0`, exact = `0.5`) |
| `PD_05` | `Series.ewm(span=4, adjust=False).mean()` | Clean Control (Causality) | **PROVEN** | Prefix `[0..4]` bit-invariant across all 4 future probes (`max_abs_diff = 0.00e+00`) |
| `PD_06` | `Series.rolling(2).var()` (small ints) | Clean Control (Exact Moments) | **PROVEN** | Exact match across all 4 windows (`max_abs_err = 0.0`) |

### `transformers==5.27.1` Live Matrix (`laglint audit-transformers`)

| Row | Model / Operation | Law | Verdict | Measured Evidence |
| :--- | :--- | :--- | :--- | :--- |
| `TF_01` | `TimesFm2_5ModelForPrediction` (`len=16 < 64`, `+500` shift) | Scale-Invariant Loss Equivariance | **FALSIFIED** | `+500` shift collapsed loss by **`1376.85x`** (`3.2063 -> 0.002329`) due to zero-pad stats bleed |
| `TF_02` | `TimesFm2_5ModelForPrediction` (full `len=64`) | Clean Control ($\text{Aff}^+(1)$) | **PROVEN** | `T(x) = 3.5*x + 500.0` equivariance (`max_abs_err = 2.40e-05`) |
| `TF_03` | `TimesFm2_5ModelForPrediction` (masked `NaN`) | Masked-`NaN` Isolation | **FALSIFIED** | Masked `NaN` poisoned **`256/256` (100.0%)** output entries to `NaN` (`NaN * 0.0 = NaN`) |
| `TF_04` | `PatchTSTForPrediction` (`ctx=24, P=6, S=6` -> dropped `[0..5]`) | Patch-Drop Receptive Cone | **FALSIFIED** | Mutating dropped prefix `[0..5]` shifted forecast by **`5.88925`** (scaler included dropped steps) |
| `TF_05` | `PatchTSTForPrediction(num_input_channels=2, share_projection=False)` | Multi-Channel Forward Contract | **FALSIFIED** | Live **`IndexError: Dimension out of range (expected [-2, 1], got 2)`** |
| `TF_06` | `PatchTSTForPrediction` (exact-divisible context) | Clean Control ($\text{Aff}^+(1)$) | **PROVEN** | `T(x) = 2.5*x + 100.0` equivariance (`max_abs_err = 4.05e-06`) |

### Non-Executing Static AST Linter (`LL000`–`LL007`) on Upstream `modeling_timesfm2_5.py`

Without importing or executing `torch` or `transformers`, `laglint lint` flags three real defects directly in upstream `transformers==5.27.1` `modeling_timesfm2_5.py`:

```text
LL005  modeling_timesfm2_5.py:502  return hidden_states * scale + loc
LL004  modeling_timesfm2_5.py:526  inc_mean = (new_values * is_valid).sum(dim=-1) / inc_count_safe
LL006  modeling_timesfm2_5.py:604  patch_padding = patched_masks_bool[..., -1]
```

---

## Installation

```bash
pip install laglint

# Optional live audit adapters
pip install "laglint[pandas]"
pip install "laglint[transformers]"
```

---

## 30-Second Quickstart

### Python API

```python
import numpy as np
import laglint as ll

# 1. Exact rational rolling variance immune to evicted-outlier cancellation
assert ll.exact_rolling_var_rational([10**9, 1, 2], window=2)[2] == ll.exact_rolling_var_rational([0, 1, 2], window=2)[2]

# 2. Prove fixed-shape temporal noninterference (catches lookahead, parity leaks & int64 leaks)
seq = ll.make_nonstationary_series(24)
assert ll.verify_temporal_noninterference(lambda x: np.roll(x, -1), seq, cutoff=12).verdict is ll.Verdict.FALSIFIED

# 3. Verify RevIN symmetric round-trip bijectivity across sub-tolerance regimes
res = ll.verify_revin_roundtrip(lambda x: x + 1e-4)
assert res.verdict is ll.Verdict.FALSIFIED

# 4. Verify masked-NaN isolation (catches NaN * 0.0 = NaN & cancelling multi-slot leaks)
mask = np.array([False, False, True, True, True, True])
assert ll.verify_masked_nan_isolation(lambda v, m: np.array([float(np.sum(v * m))]), np.ones(6), mask).verdict is ll.Verdict.FALSIFIED

# 5. Non-executing static AST linter (LL000-LL007)
findings = ll.lint_source("y = df.rolling(3, center=True).mean()\nz = df.bfill()\n")
assert [f.rule_id for f in findings] == ["LL001", "LL002"]

# 6. Generate a zero-dependency standalone witness runnable under `python3 -I -S -O`
repro_py = ll.emit_standalone_reproducer(
    title="Evicted 1e9 outlier variance wipe",
    check_id="LL_WINDOW_EVICTION",
    values=[10**9, 1, 2],
    window=2,
    observed_value=0.0,
    metric="var",
)
```

### CLI

```bash
# Run instant synthetic showcase (<100 ms, exits 0)
laglint demo

# Run 26-case self-verifying conformance benchmark (<15 ms, `-O` safe)
laglint bench --html bench.html --sarif bench.sarif

# Static AST temporal-leakage & RevIN/mask linter (exits 1 on findings, supports SARIF 2.1.0)
laglint lint src/ --sarif laglint.sarif

# Audit a point-in-time feature ledger JSON (supports ISO-8601 and exact nanosecond ints > 2^53)
laglint check-ledger ledger.json

# Run live offline CPU matrices against installed pandas / transformers
laglint audit-pandas --json
laglint audit-transformers --html tf_report.html
```

### `pytest` Plugin (`pytest11`)

Installing `laglint` automatically registers 6 lazy fixtures (PEP 562 lazy loading guarantees importing `laglint.pytest_plugin` never eagerly loads NumPy for unrelated tests):

- `laglint_causality_prover`
- `laglint_window_oracle`
- `laglint_revin_prover`
- `laglint_linter`
- `laglint_minimizer`
- `laglint_reporter`

```python
def test_my_feature_pipeline_is_causal(laglint_causality_prover):
    seq = laglint_causality_prover["make_series"](32)
    res = laglint_causality_prover["verify_noninterference"](my_feature_fn, seq, cutoff=16)
    assert res.verdict.value == "PROVEN"
```

---

## Documentation

- [CONTRACTS.md](CONTRACTS.md) — Formal mathematical contracts, 4-valued Verdict lattice, tolerance semantics, and CLI exit codes.
- [docs/DESIGN.md](docs/DESIGN.md) — Exact rational oracle architecture, probe design, AST rule catalog (`LL000`–`LL007`), and standalone `ddmin` witness replay.
- [examples/01_quickstart_causality_audit.py](examples/01_quickstart_causality_audit.py) — End-to-end runnable demo script.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
