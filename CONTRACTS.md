# laglint Formal Contracts

This document specifies the exact mathematical invariants, verdict semantics, domain guards, and CLI exit contracts enforced by `laglint`.

## 1. Four-Valued Verdict Lattice

Every check returns a `CheckResult` with a `Verdict`:

| Verdict | Meaning | Dominance in `aggregate_verdicts` |
| :--- | :--- | :--- |
| `FALSIFIED` | A concrete, reproducible counterexample violated a mathematical invariant (e.g., lookahead drift, Cauchy–Schwarz breach, masked-`NaN` poison). | 1 (highest) |
| `CONTRACT_BREACH` | Output violated structural/domain preconditions (complex/string/bool output, wrong shape, non-finite `Inf` baseline). | 2 |
| `UNKNOWN` | Precondition prevented proving or falsifying the law (e.g., all-`NaN` vacuous prefix, non-deterministic baseline, empty ledger, zero uncovered patch steps, optional library absent). | 3 |
| `PROVEN` | All finite checks and probes passed within the declared `(atol, rtol)` bounds. | 4 (lowest; requires at least one check and zero non-`PROVEN` siblings) |

Empty verdict sets always aggregate to `UNKNOWN` (never vacuous `PROVEN`).

## 2. Five Formal Invariants

### Law 1 — Filtration Causality & Point-in-Time Noninterference (`laglint.causality`)
- **Fixed-Shape Temporal Noninterference:** For any valid cutoff $0 \le c < T - 1$ and every non-empty future probe $x'$ agreeing with $x$ on $t \le c$, the outputs must satisfy $f(x')_{\le c} \approx f(x)_{\le c}$ within `(atol, rtol)` (default `0.0, 0.0`).
  - Baseline determinism is checked first (stochastic/stateful callables return `UNKNOWN`).
  - Baseline `Inf` values return `CONTRACT_BREACH`; all-`NaN` prefixes return `UNKNOWN`.
  - Default probes (`impulse_next`, `odd_fractional_shift`, `negate_future`, `seeded_random_suffix`) guarantee integer parity flips, scale-aware shifts, and multi-channel asymmetry.
- **Streaming Truncation Parity:** Appending future observations $x_{c+1:T}$ must not change historical outputs relative to running on the truncated prefix $x_{0:c+1}$.
- **Entity Isolation:** Evaluating `[A]`, `[A, B]`, `[B, A]`, and `[A, C]` must yield identical outputs for entity `A`.
- **Point-in-Time Ledger:** Every `AvailabilityRecord(entity_id, feature_name, event_time, available_time, prediction_time)` must satisfy `available_time <= prediction_time` using exact integer comparison when timestamps are integers (preserving precision above $2^{53}$). Future-known covariates (`event_time > prediction_time` with `available_time <= prediction_time`) are explicitly allowed.

### Law 2 — Exact Rational Rolling Moments & Eviction Memorylessness (`laglint.window`)
- Exact `fractions.Fraction` oracles compute rolling `mean`, `var`, `skew`, `corr`, and `rank_pct` while preserving native `np.int64` precision above $2^{53}$ and dimensionless scale normalization at $10^{\pm 120}$.
- Warmup and undefined (`None`) slots are enforced bidirectionally: observed outputs MUST be `NaN` where the exact oracle is undefined and finite where it is defined.
- Strict mathematical bounds are enforced without slack: $|r| \le 1.0$ (Cauchy–Schwarz) and $0 < p \le 1.0$ (percentile rank).
- `verify_window_eviction` snapshots the baseline output immediately before running the poisoned input (defeating reused mutable output buffers) and compares elementwise across all channels.

### Law 3 — RevIN Positive-Affine Equivariance & Round-Trip Bijectivity (`laglint.revin`)
- `verify_affine_equivariance` enforces $F(\alpha x + \beta) \approx \alpha F(x) + \beta$ for $\alpha > 0$, rejecting the identity transform $(\alpha = 1, \beta = 0)$ and returning `UNKNOWN` if expected values overflow `float64`.
- `verify_revin_roundtrip` enforces `denorm(norm(x)) ≈ x` across `normal_scale`, `sub_tolerance_tiny_var`, and `constant_series` using a span-anchored + `dtype`-ULP bound (`atol + rtol * x_span + 8 * eps_dtype * max|x|`).

### Law 4 — Masked-`NaN` Isolation (`laglint.revin.verify_masked_nan_isolation`)
- Places `NaN`, `+Inf`, `-Inf`, extreme finite values, and asymmetric multi-slot probes in masked-out (`valid == False`) positions and verifies that outputs remain finite and identical to clean baselines.

### Law 5 — Patch-Drop Receptive-Cone Isolation (`laglint.revin.verify_dropped_prefix_isolation`)
- `PatchSpec.uncovered_indices()` enumerates every context index not covered by any patch (leading prefix drops, trailing suffix drops, and internal gaps when `patch_stride > patch_length`).
- Mutating uncovered indices (both jointly and individually) must produce identical output shapes and values.

## 3. Tolerance & Input Validation
- `validate_tolerance` rejects `bool`, `np.bool_`, `NaN`, `±Inf`, negative numbers, and overflow integers (`10**400`).
- Real-numeric extractors reject `complex`, `bool`, `str`, and `object` arrays with `CONTRACT_BREACH`.

## 4. CLI Exit Codes

| Exit Code | Meaning |
| :---: | :--- |
| `0` | All checks `PROVEN` (or `demo` / passing `bench` / clean `lint`) |
| `1` | One or more `FALSIFIED` defects or static lint findings detected |
| `2` | `CONTRACT_BREACH` without `FALSIFIED` |
| `3` | `UNKNOWN` (e.g., optional adapter missing or vacuous input) |
| `4` | CLI usage error, invalid input JSON/schema, or I/O error |
