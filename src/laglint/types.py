"""Core typed contracts, verdicts, overflow-safe comparison, and strict RFC-8259 JSON for laglint."""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray

__version__ = "0.1.0"


class Verdict(str, Enum):
    """Four-valued verification outcome."""

    PROVEN = "PROVEN"
    FALSIFIED = "FALSIFIED"
    CONTRACT_BREACH = "CONTRACT_BREACH"
    UNKNOWN = "UNKNOWN"


class FindingKind(str, Enum):
    """Distinguishes unambiguous temporal/numerical defects from parity hazards."""

    DEFECT = "DEFECT"
    CONTRACT_BREACH = "CONTRACT_BREACH"
    PARITY_HAZARD = "PARITY_HAZARD"
    DOC_AMBIGUOUS = "DOC_AMBIGUOUS"
    CLEAN = "CLEAN"


class Severity(str, Enum):
    """Finding severity level."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


def is_strict_int(value: Any) -> bool:
    """True iff `value` is an exact integer (Python int or NumPy integer, excluding bool/np.bool_)."""
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, np.integer, numbers.Integral))


def validate_tolerance(value: Any, name: str = "tolerance") -> float:
    """Validate that a numerical tolerance is finite, non-negative, and not a bool."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating, numbers.Real)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float64: {value!r}") from exc
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return fval


def aggregate_verdicts(verdicts: Iterable[Verdict]) -> Verdict:
    """Single fail-closed verdict reducer (empty -> UNKNOWN; validates every element is a Verdict)."""
    items = list(verdicts)
    if not items:
        return Verdict.UNKNOWN
    for v in items:
        if not isinstance(v, Verdict):
            raise TypeError(f"Expected Verdict member, got {v!r}")
    seen = set(items)
    if Verdict.FALSIFIED in seen:
        return Verdict.FALSIFIED
    if Verdict.CONTRACT_BREACH in seen:
        return Verdict.CONTRACT_BREACH
    if Verdict.UNKNOWN in seen:
        return Verdict.UNKNOWN
    if seen == {Verdict.PROVEN}:
        return Verdict.PROVEN
    return Verdict.UNKNOWN


def extract_real_array(
    raw: Any,
    *,
    check_id: str,
    name: str,
    label: str,
    allow_bool: bool = False,
) -> tuple[NDArray[Any] | None, CheckResult | None]:
    """Validate raw array is real numeric (rejects complex, strings, objects, empty) and deep-copy it.

    Preserves native integer dtype when `raw` is integer (so 2^53 vs 2^53 + 1 is never lost!),
    otherwise converts cleanly to a copied `float64` ndarray.
    """
    arr = np.asarray(raw)
    allowed_kinds = "biuf" if allow_bool else "iuf"
    if np.iscomplexobj(arr) or arr.dtype.kind not in allowed_kinds:
        return None, CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.CONTRACT_BREACH,
            kind=FindingKind.CONTRACT_BREACH,
            severity=Severity.CRITICAL,
            summary=f"{label} must be real numeric (got dtype={arr.dtype}).",
            metrics={"dtype": str(arr.dtype)},
        )
    if arr.size == 0:
        return None, CheckResult(
            check_id=check_id,
            name=name,
            verdict=Verdict.UNKNOWN,
            kind=FindingKind.DOC_AMBIGUOUS,
            severity=Severity.LOW,
            summary=f"{label} returned an empty tensor {arr.shape}.",
            metrics={"shape": list(arr.shape)},
        )
    if arr.dtype.kind in ("i", "u"):
        return np.array(arr, copy=True), None
    return np.array(arr, dtype=np.float64, copy=True), None


def safe_elements_close(
    a: NDArray[Any],
    b: NDArray[Any],
    *,
    atol: float,
    rtol: float,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Overflow-safe elementwise closeness check avoiding `inf <= inf` false proofs at ±1e308.

    For integer arrays with `atol == 0 and rtol == 0`, performs exact integer comparison
    (preserving precision above 2^53!).
    """
    if a.dtype.kind in ("i", "u") and b.dtype.kind in ("i", "u") and atol == 0.0 and rtol == 0.0:
        eq = np.asarray(a == b, dtype=np.bool_)
        # Compute float diff safely for diagnostics
        diff_f = np.abs(a.astype(np.float64) - b.astype(np.float64))
        diff_f = np.where(~eq & (diff_f == 0.0), 1.0, diff_f)
        return eq, np.asarray(diff_f, dtype=np.float64)

    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    scale = np.maximum(np.abs(af), np.abs(bf))

    # Avoid overflow in `af - bf` by scaling down where `scale > 1e150`
    large = scale > 1e150
    safe_s = np.where(large, scale, 1.0)
    af_s = np.where(large, af / safe_s, af)
    bf_s = np.where(large, bf / safe_s, bf)
    diff_s = np.abs(af_s - bf_s)
    bound_s = np.where(large, (atol / safe_s) + rtol, atol + rtol * scale)

    both_finite = np.isfinite(af) & np.isfinite(bf)
    ok = both_finite & np.isfinite(diff_s) & np.isfinite(bound_s) & (diff_s <= bound_s)
    with np.errstate(over="ignore", invalid="ignore"):
        raw_diff = np.abs(af - bf)
    return np.asarray(ok, dtype=np.bool_), np.asarray(raw_diff, dtype=np.float64)


@dataclass(frozen=True)
class AvailabilityRecord:
    """One point-in-time feature observation in an as-of ledger.

    Preserves exact arbitrary-precision integer timestamps (e.g. nanoseconds `> 2^53`).
    """

    entity_id: str
    feature_name: str
    event_time: int | float
    available_time: int | float
    prediction_time: int | float

    def validate(self) -> None:
        if not isinstance(self.entity_id, str) or not self.entity_id:
            raise ValueError(f"entity_id must be a non-empty string, got {self.entity_id!r}")
        if not isinstance(self.feature_name, str) or not self.feature_name:
            raise ValueError(f"feature_name must be a non-empty string, got {self.feature_name!r}")
        for fname, val in (
            ("event_time", self.event_time),
            ("available_time", self.available_time),
            ("prediction_time", self.prediction_time),
        ):
            if isinstance(val, (bool, np.bool_)):
                raise ValueError(f"{fname} must be numeric, not bool: {val!r}")
            if isinstance(val, (int, np.integer)):
                continue
            if isinstance(val, (float, np.floating)):
                if not math.isfinite(float(val)):
                    raise ValueError(f"{fname} must be finite, got {val!r}")
                continue
            raise ValueError(f"{fname} must be finite int or float, got {val!r}")


@dataclass(frozen=True)
class PatchSpec:
    """Exact integer patchify specification for neural time-series models (PatchTST / TimesFM)."""

    context_length: int
    patch_length: int
    patch_stride: int
    drop_prefix: bool = True

    def validate(self) -> None:
        for fname, val in (
            ("context_length", self.context_length),
            ("patch_length", self.patch_length),
            ("patch_stride", self.patch_stride),
        ):
            if not is_strict_int(val) or int(val) < 1:
                raise ValueError(f"{fname} must be an int >= 1, got {val!r}")
        if self.patch_length > self.context_length:
            raise ValueError(
                f"patch_length ({self.patch_length}) must be <= context_length ({self.context_length})"
            )
        if not isinstance(self.drop_prefix, bool):
            raise ValueError("drop_prefix must be a bool")

    @property
    def num_patches(self) -> int:
        return (self.context_length - self.patch_length) // self.patch_stride + 1

    @property
    def covered_length(self) -> int:
        return self.patch_length + self.patch_stride * (self.num_patches - 1)

    @property
    def dropped_prefix_length(self) -> int:
        return (self.context_length - self.covered_length) if self.drop_prefix else 0

    @property
    def dropped_suffix_length(self) -> int:
        return 0 if self.drop_prefix else (self.context_length - self.covered_length)

    def covered_indices(self) -> set[int]:
        """Exact set of context indices covered by at least one patch (handles stride > patch_length gaps!)."""
        self.validate()
        offset = self.dropped_prefix_length
        covered: set[int] = set()
        for p in range(self.num_patches):
            start = offset + p * self.patch_stride
            covered.update(range(start, start + self.patch_length))
        return covered

    def uncovered_indices(self) -> list[int]:
        """Exact sorted list of context indices NOT covered by any patch (prefix, suffix, and internal stride gaps)."""
        covered = self.covered_indices()
        return [i for i in range(self.context_length) if i not in covered]


@dataclass(frozen=True)
class CheckResult:
    """Single atomic conformance check result."""

    check_id: str
    name: str
    verdict: Verdict
    kind: FindingKind
    severity: Severity
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    remediation: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "name": self.name,
            "verdict": self.verdict.value,
            "kind": self.kind.value,
            "severity": self.severity.value,
            "summary": self.summary,
            "metrics": _sanitize_json(self.metrics),
            "remediation": self.remediation,
            "evidence": _sanitize_json(self.evidence),
        }


@dataclass(frozen=True)
class LintFinding:
    """Single static AST temporal-leakage lint finding (1-based line, 0-based char column)."""

    rule_id: str
    severity: Severity
    path: str
    line: int
    column: int
    message: str
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "path": self.path,
            "line": self.line,
            "column": self.column,
            "message": self.message,
            "snippet": self.snippet,
        }


@dataclass(frozen=True)
class AuditReport:
    """Aggregated conformance report across one or more checks."""

    target: str
    checks: tuple[CheckResult, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def overall_verdict(self) -> Verdict:
        return aggregate_verdicts(c.verdict for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        counts: dict[str, int] = {v.value: 0 for v in Verdict}
        for check in self.checks:
            counts[check.verdict.value] += 1
        return {
            "tool": "laglint",
            "version": __version__,
            "target": self.target,
            "overall_verdict": self.overall_verdict.value,
            "counts": counts,
            "metadata": _sanitize_json(self.metadata),
            "checks": [c.to_dict() for c in self.checks],
        }

    def to_json(self, indent: int = 2) -> str:
        return dumps_strict_json(self.to_dict(), indent=indent)


def _sanitize_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays (incl. np.longdouble) and non-finite floats into strict RFC-8259 JSON."""
    if isinstance(obj, Enum):
        return obj.value
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        out_dict: dict[str, Any] = {}
        for k, v in obj.items():
            key_s = k.value if isinstance(k, Enum) else str(k)
            out_dict[key_s] = _sanitize_json(v)
        return out_dict
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]

    dtype = getattr(obj, "dtype", None)
    ndim = getattr(obj, "ndim", None)
    if dtype is not None and ndim == 0:
        kind = getattr(dtype, "kind", "")
        if kind == "b":
            return bool(obj)
        if kind in ("i", "u"):
            return int(obj)
        if kind == "f":
            try:
                return _sanitize_json(float(obj))
            except OverflowError:
                return str(obj)
        if kind == "c":
            return {"real": _sanitize_json(float(obj.real)), "imag": _sanitize_json(float(obj.imag))}
        return str(obj)
    tolist_fn = getattr(obj, "tolist", None)
    if callable(tolist_fn) and ndim is not None:
        return _sanitize_json(tolist_fn())
    return str(obj)


def dumps_strict_json(payload: Any, indent: int | None = 2) -> str:
    """Serialize strictly RFC-8259 JSON (allow_nan=False, deterministic keys)."""
    return json.dumps(_sanitize_json(payload), indent=indent, sort_keys=True, allow_nan=False)
