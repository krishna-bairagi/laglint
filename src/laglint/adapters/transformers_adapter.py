"""Optional live offline CPU adapter for Hugging Face `transformers` time-series foundation models.

Hardened guarantees:
  - Preserves & restores caller's global `torch` RNG state.
  - Strict finiteness & zero-loss handling in `TF_01` (zero NaN/Inf bypass!).
  - Validates shape `(1, 4, 2)` and finiteness on `TF_05` (PatchTST multi-channel forward).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from laglint.revin import (
    verify_affine_equivariance,
    verify_dropped_prefix_isolation,
    verify_masked_nan_isolation,
)
from laglint.types import (
    AuditReport,
    CheckResult,
    FindingKind,
    PatchSpec,
    Severity,
    Verdict,
)


def _import_tf_torch() -> tuple[Any, Any] | None:
    try:
        import torch
        import transformers

        return transformers, torch
    except (ImportError, OSError, ValueError):
        return None


@contextmanager
def _scoped_torch_seed(torch_mod: Any, seed: int = 0) -> Iterator[None]:
    get_state = getattr(torch_mod.random, "get_rng_state", None)
    set_state = getattr(torch_mod.random, "set_rng_state", None)
    saved = get_state() if callable(get_state) else None
    try:
        if hasattr(torch_mod, "manual_seed"):
            torch_mod.manual_seed(seed)
        yield
    finally:
        if saved is not None and callable(set_state):
            set_state(saved)


def run_transformers_matrix() -> AuditReport:
    """Run a 6-row live offline CPU audit matrix against installed `transformers` time-series models."""
    pair = _import_tf_torch()
    if pair is None:
        return AuditReport(
            target="transformers-ts-matrix",
            checks=(
                CheckResult(
                    check_id="LL_ADAPTER_MISSING",
                    name="transformers/torch Adapter Availability",
                    verdict=Verdict.UNKNOWN,
                    kind=FindingKind.DOC_AMBIGUOUS,
                    severity=Severity.INFO,
                    summary="Optional dependencies `transformers` and/or `torch` are not installed.",
                    remediation="Install optional extra: `pip install laglint[transformers]` and `torch`.",
                ),
            ),
            metadata={"transformers_installed": False},
        )

    tf, torch = pair
    tf_ver = getattr(tf, "__version__", "unknown")
    checks: list[CheckResult] = []

    def _run_row(cid: str, label: str, fn: Any) -> None:
        try:
            with _scoped_torch_seed(torch, 0):
                res: CheckResult = fn()
            checks.append(
                CheckResult(
                    check_id=cid,
                    name=label,
                    verdict=res.verdict,
                    kind=res.kind,
                    severity=res.severity,
                    summary=res.summary,
                    metrics=res.metrics,
                    remediation=res.remediation,
                )
            )
        except Exception as exc:
            checks.append(
                CheckResult(
                    check_id=cid,
                    name=label,
                    verdict=Verdict.UNKNOWN,
                    kind=FindingKind.DOC_AMBIGUOUS,
                    severity=Severity.LOW,
                    summary=f"Row isolated after runtime error: {type(exc).__name__}: {exc}",
                )
            )

    def _build_timesfm() -> Any:
        cfg = tf.TimesFm2_5Config(
            patch_length=8,
            context_length=64,
            horizon_length=16,
            output_quantile_len=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            quantiles=[0.1, 0.5, 0.9],
        )
        return tf.TimesFm2_5ModelForPrediction(cfg).eval()

    # Row 1: TimesFM 2.5 short context (len=16 < 64) +500 DC shift breaks scale-invariant loss
    def _row1() -> CheckResult:
        if not hasattr(tf, "TimesFm2_5ModelForPrediction"):
            return CheckResult("TF_01", "TimesFM 2.5", Verdict.UNKNOWN, FindingKind.DOC_AMBIGUOUS, Severity.INFO, "TimesFm2_5ModelForPrediction absent")
        mod = _build_timesfm()
        with torch.no_grad():
            x = torch.linspace(1.0, 2.0, 16)
            y = torch.linspace(2.0, 3.0, 16).unsqueeze(0)
            l1 = float(mod(past_values=[x], future_values=y).loss)
            l2 = float(mod(past_values=[x + 500.0], future_values=y + 500.0).loss)
        if not (math.isfinite(l1) and math.isfinite(l2)):
            return CheckResult(
                check_id="TF_01_TIMESFM25_SHORT_SHIFT_LOSS",
                name="TimesFM 2.5 Short-Context Shift Loss Invariance",
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=f"Non-finite loss encountered during shift-invariance audit (l1={l1}, l2={l2}).",
                metrics={"loss_base": l1, "loss_shifted": l2},
            )
        if l1 == 0.0 and l2 == 0.0:
            return CheckResult(
                check_id="TF_01_TIMESFM25_SHORT_SHIFT_LOSS",
                name="TimesFM 2.5 Short-Context Shift Loss Invariance",
                verdict=Verdict.PROVEN,
                kind=FindingKind.CLEAN,
                severity=Severity.INFO,
                summary="Both base and shifted losses are identically 0.0.",
                metrics={"loss_base": 0.0, "loss_shifted": 0.0, "collapse_ratio": 1.0},
            )
        denom = max(abs(l1), abs(l2), 1e-12)
        rel_diff = abs(l1 - l2) / denom
        ratio = l1 / max(abs(l2), 1e-30)
        if not (rel_diff <= 1e-2):
            return CheckResult(
                check_id="TF_01_TIMESFM25_SHORT_SHIFT_LOSS",
                name="TimesFM 2.5 Short-Context Shift Loss Invariance",
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=f"Short-context (16 < 64) +500 shift collapsed scale-invariant loss by {ratio:.2f}x ({l1:.4f} -> {l2:.6f}).",
                metrics={"loss_base": l1, "loss_shifted": l2, "collapse_ratio": ratio, "rel_diff": rel_diff},
                remediation="Compute global RevIN statistics strictly over unpadded observations (excluding front zero-padding).",
            )
        return CheckResult(
            check_id="TF_01_TIMESFM25_SHORT_SHIFT_LOSS",
            name="TimesFM 2.5 Short-Context Shift Loss Invariance",
            verdict=Verdict.PROVEN,
            kind=FindingKind.CLEAN,
            severity=Severity.INFO,
            summary=f"Short-context loss is shift-invariant (ratio={ratio:.6f}, rel_diff={rel_diff:.2e}).",
            metrics={"loss_base": l1, "loss_shifted": l2, "collapse_ratio": ratio},
        )

    _run_row("TF_01_TIMESFM25_SHORT_SHIFT_LOSS", "TimesFM 2.5 short-context +500 shift loss", _row1)

    # Row 2: TimesFM 2.5 full-context (len=64) clean negative control
    def _row2() -> CheckResult:
        if not hasattr(tf, "TimesFm2_5ModelForPrediction"):
            return CheckResult("TF_02", "TimesFM 2.5", Verdict.UNKNOWN, FindingKind.DOC_AMBIGUOUS, Severity.INFO, "TimesFm2_5ModelForPrediction absent")
        mod = _build_timesfm()

        def _pred(arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            with torch.no_grad():
                t = torch.tensor(arr, dtype=torch.float32)
                return np.asarray(mod(past_values=[t]).full_predictions.detach().cpu().numpy(), dtype=np.float64)

        return verify_affine_equivariance(_pred, np.linspace(1.0, 2.0, 64), alpha=3.5, beta=500.0, atol=1e-3, rtol=1e-4)

    _run_row("TF_02_TIMESFM25_FULL_AFFINE_CLEAN", "TimesFM 2.5 full-context Aff+(1) clean control", _row2)

    # Row 3: TimesFM 2.5 masked NaN poisons 100% of last_hidden_state
    def _row3() -> CheckResult:
        if not hasattr(tf, "TimesFm2_5ModelForPrediction"):
            return CheckResult("TF_03", "TimesFM 2.5", Verdict.UNKNOWN, FindingKind.DOC_AMBIGUOUS, Severity.INFO, "TimesFm2_5ModelForPrediction absent")
        mod = _build_timesfm()

        def _masked_fwd(vals: np.ndarray[Any, Any], valid_mask: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            with torch.no_grad():
                pv = torch.tensor(vals, dtype=torch.float32).unsqueeze(0)
                pad_mask = torch.tensor((~valid_mask).astype(np.int64)).unsqueeze(0)
                out = mod.model(past_values=pv, past_values_padding=pad_mask)
                return np.asarray(out.last_hidden_state.detach().cpu().numpy(), dtype=np.float64)

        obs_mask = np.ones(64, dtype=bool)
        obs_mask[0] = False
        return verify_masked_nan_isolation(_masked_fwd, np.linspace(1.0, 2.0, 64), obs_mask)

    _run_row("TF_03_TIMESFM25_MASKED_NAN", "TimesFM 2.5 masked NaN poisoning (NaN * 0.0 = NaN)", _row3)

    # Row 4: PatchTST dropped prefix steps [0..5] leak into forecast via scaler
    def _row4() -> CheckResult:
        if not hasattr(tf, "PatchTSTForPrediction"):
            return CheckResult("TF_04", "PatchTST", Verdict.UNKNOWN, FindingKind.DOC_AMBIGUOUS, Severity.INFO, "PatchTSTForPrediction absent")
        pcfg = tf.PatchTSTConfig(
            num_input_channels=1, context_length=30, prediction_length=8,
            patch_length=8, patch_stride=8, d_model=16, num_attention_heads=2, num_hidden_layers=1, ffn_dim=32,
        )
        pmod = tf.PatchTSTForPrediction(pcfg).eval()

        def _pfwd(arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            with torch.no_grad():
                t = torch.tensor(arr, dtype=torch.float32).reshape(1, 30, 1)
                return np.asarray(pmod(past_values=t).prediction_outputs.detach().cpu().numpy(), dtype=np.float64)

        spec = PatchSpec(context_length=30, patch_length=8, patch_stride=8, drop_prefix=True)
        return verify_dropped_prefix_isolation(_pfwd, np.ones(30, dtype=np.float64), spec)

    _run_row("TF_04_PATCHTST_DROPPED_PREFIX", "PatchTST dropped prefix [0..5] scaler leak", _row4)

    # Row 5: PatchTST(num_input_channels=2, share_projection=False) live IndexError + output validation
    def _row5() -> CheckResult:
        if not hasattr(tf, "PatchTSTForPrediction"):
            return CheckResult("TF_05", "PatchTST", Verdict.UNKNOWN, FindingKind.DOC_AMBIGUOUS, Severity.INFO, "PatchTSTForPrediction absent")
        pcfg = tf.PatchTSTConfig(
            num_input_channels=2, share_projection=False, context_length=16, prediction_length=4,
            patch_length=4, patch_stride=4, d_model=16, num_attention_heads=2, num_hidden_layers=1, ffn_dim=32,
        )
        pmod = tf.PatchTSTForPrediction(pcfg).eval()
        try:
            with torch.no_grad():
                out = pmod(past_values=torch.ones(1, 16, 2))
        except (IndexError, RuntimeError, TypeError) as exc:
            return CheckResult(
                check_id="TF_05_PATCHTST_SHARE_PROJ_CRASH",
                name="PatchTST share_projection=False Multi-Channel Forward",
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=f"PatchTSTForPrediction(num_input_channels=2, share_projection=False) crashed with {type(exc).__name__}: {exc}",
                remediation="Avoid clobbering loop tensor `pooled_embedding` and preserve channel dim before Flatten(start_dim=2).",
            )
        preds = getattr(out, "prediction_outputs", None)
        if preds is None:
            return CheckResult(
                check_id="TF_05_PATCHTST_SHARE_PROJ_CRASH",
                name="PatchTST share_projection=False Multi-Channel Forward",
                verdict=Verdict.CONTRACT_BREACH,
                kind=FindingKind.CONTRACT_BREACH,
                severity=Severity.HIGH,
                summary="PatchTSTForPrediction returned missing `prediction_outputs`.",
            )
        arr = np.asarray(preds.detach().cpu().numpy() if hasattr(preds, "detach") else preds, dtype=np.float64)
        if arr.shape != (1, 4, 2) or not np.all(np.isfinite(arr)):
            return CheckResult(
                check_id="TF_05_PATCHTST_SHARE_PROJ_CRASH",
                name="PatchTST share_projection=False Multi-Channel Forward",
                verdict=Verdict.FALSIFIED,
                kind=FindingKind.DEFECT,
                severity=Severity.CRITICAL,
                summary=f"Invalid prediction_outputs shape {arr.shape} (expected (1, 4, 2)) or non-finite values.",
            )
        return CheckResult(
            check_id="TF_05_PATCHTST_SHARE_PROJ_CRASH",
            name="PatchTST share_projection=False Multi-Channel Forward",
            verdict=Verdict.PROVEN,
            kind=FindingKind.CLEAN,
            severity=Severity.INFO,
            summary="PatchTSTForPrediction(share_projection=False) produced finite (1, 4, 2) predictions cleanly.",
        )

    _run_row("TF_05_PATCHTST_SHARE_PROJ_CRASH", "PatchTST share_projection=False multi-channel forward", _row5)

    # Row 6: Clean control — PatchTST with exact divisible context_length=32
    def _row6() -> CheckResult:
        if not hasattr(tf, "PatchTSTForPrediction"):
            return CheckResult("TF_06", "PatchTST", Verdict.UNKNOWN, FindingKind.DOC_AMBIGUOUS, Severity.INFO, "PatchTSTForPrediction absent")
        pcfg = tf.PatchTSTConfig(
            num_input_channels=1, context_length=32, prediction_length=8,
            patch_length=8, patch_stride=8, d_model=16, num_attention_heads=2, num_hidden_layers=1, ffn_dim=32,
        )
        pmod = tf.PatchTSTForPrediction(pcfg).eval()

        def _pfwd(arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            with torch.no_grad():
                t = torch.tensor(arr, dtype=torch.float32).reshape(1, 32, 1)
                return np.asarray(pmod(past_values=t).prediction_outputs.detach().cpu().numpy(), dtype=np.float64)

        return verify_affine_equivariance(_pfwd, np.linspace(1.0, 4.0, 32), alpha=2.5, beta=100.0, atol=1e-3, rtol=1e-4)

    _run_row("TF_06_PATCHTST_EXACT_AFFINE_CLEAN", "PatchTST exact-divisible context Aff+(1) clean control", _row6)

    return AuditReport(
        target=f"transformers=={tf_ver}",
        checks=tuple(checks),
        metadata={"transformers_version": tf_ver, "matrix_rows": len(checks)},
    )
