"""Non-executing static AST linter for temporal leakage & time-series DSP/RevIN bugs (LL000-LL007).

Hardened guarantees:
  - Never imports or executes scanned files; reads with `tokenize.open` (`utf-8-sig` fallback)
    and splits lines strictly on `\\r\\n|\\r|\\n`.
  - Zero `float()` overflow on huge integer literals (`-999...999`).
  - Resolves positional `rolling(3, None, True)`, list `shift(periods=[1, -1])`, `.backfill()`,
    `sosfiltfilt`, and `np.roll(x, -k)` while suppressing non-leaking `rolling(1, center=True)`
    and column-axis `axis=1` operations.
  - Token-based identifier matching in LL004 (no single-letter `"x"` substring false positives!)
    unwrapping `.float()`, `.astype(...)`, subscripts, and `AugAssign` (`x *= mask`).
  - Cross-method class-level RevIN `safe_scale`/clamping analysis in LL005.
  - Catches BOTH `[..., -1]` and `[:, :, -1]` in LL006.
  - Allowlisted real dataset splitters + `(line, col)` source ordering in LL007 (never flags `"a,b".split()`!).
"""

from __future__ import annotations

import ast
import re
import tokenize
from collections.abc import Mapping
from pathlib import Path

from laglint.types import LintFinding, Severity

_SKIP_DIRS = frozenset({"__pycache__", ".venv", "venv", "node_modules", ".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist"})
_MASK_TOKENS = frozenset({"mask", "masks", "valid", "observed", "indicator", "pad", "padding", "keep"})
_VALUE_TOKENS = frozenset({"val", "vals", "value", "values", "data", "series", "x", "past", "inputs", "tensor", "signal"})
_REAL_SPLITTER_NAMES = frozenset(
    {
        "train_test_split",
        "temporal_split",
        "time_series_split",
        "time_split",
        "walk_forward_split",
        "timeseriessplit",
        "chronological_split",
    }
)
_LINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")


def _name_of(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _base_ident_of(node: ast.AST) -> str | None:
    """Unwrap `.astype(...)`, `.float()`, `.to(...)`, and subscripts to find the underlying identifier."""
    cur: ast.AST = node
    while True:
        if isinstance(cur, ast.Name):
            return cur.id
        if isinstance(cur, ast.Attribute):
            return cur.attr
        if isinstance(cur, ast.Subscript):
            cur = cur.value
            continue
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
            if cur.func.attr in ("astype", "float", "double", "half", "to", "type", "bool", "int", "long", "unsqueeze", "squeeze", "view", "reshape"):
                cur = cur.func.value
                continue
        return None


def _ident_tokens(name: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", name.lower()) if tok}


def _is_int_value(node: ast.AST, expected: int) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value == expected
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
            return -node.operand.value == expected
    return False


def _is_neg_number(node: ast.AST) -> bool:
    """Exact integer/float sign test (NEVER calls float() on arbitrary-precision ints!)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value < 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
            return node.operand.value > 0
    return False


def _has_neg_period(node: ast.AST) -> bool:
    if _is_neg_number(node):
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(_is_neg_number(elt) for elt in node.elts)
    return False


def _is_col_axis(kw_map: Mapping[str, ast.AST]) -> bool:
    ax = kw_map.get("axis")
    if ax is None:
        return False
    if _is_int_value(ax, 1):
        return True
    return isinstance(ax, ast.Constant) and ax.value == "columns"


def _is_truthy_const(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return node.value
        if isinstance(node.value, int):
            return node.value != 0
    return False


def _byte_col_to_char_col(line_text: str, byte_offset: int) -> int:
    raw = line_text.encode("utf-8")
    clamped = max(0, min(byte_offset, len(raw)))
    return len(raw[:clamped].decode("utf-8", errors="ignore"))


def _line_snippet(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def _walk_without_nested_scopes(node: ast.AST) -> list[ast.AST]:
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = list(reversed(list(ast.iter_child_nodes(node))))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        nodes.append(cur)
        stack.extend(reversed(list(ast.iter_child_nodes(cur))))
    return nodes


def _contains_scale_clamp(node: ast.AST) -> bool:
    """Detect `where(scale < eps, ...)` / `clamp(scale, min=...)` scale-floor definitions."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            cname = (_name_of(sub.func) or "").lower()
            if cname in ("where", "clamp", "maximum", "clip"):
                for arg in sub.args:
                    for inner in ast.walk(arg):
                        if (_name_of(inner) or "").lower() in ("scale", "std", "sigma"):
                            return True
    return False


class _TemporalAstVisitor(ast.NodeVisitor):
    def __init__(self, path_str: str, lines: list[str]) -> None:
        self.path_str = path_str
        self.lines = lines
        self.findings: list[LintFinding] = []
        self._seen: set[tuple[str, int, int, str]] = set()

    def _emit(self, rule_id: str, severity: Severity, node: ast.AST, message: str, op_tag: str = "") -> None:
        lineno = getattr(node, "lineno", 1)
        byte_col = getattr(node, "col_offset", 0)
        line_text = self.lines[lineno - 1] if 1 <= lineno <= len(self.lines) else ""
        char_col = _byte_col_to_char_col(line_text, byte_col)
        key = (rule_id, lineno, char_col, op_tag)
        if key in self._seen:
            return
        self._seen.add(key)
        self.findings.append(
            LintFinding(
                rule_id=rule_id,
                severity=severity,
                path=self.path_str,
                line=lineno,
                column=char_col,
                message=message,
                snippet=line_text.strip(),
            )
        )

    def _check_mask_mult(self, left: ast.AST, right: ast.AST, node: ast.AST) -> None:
        lname = _base_ident_of(left)
        rname = _base_ident_of(right)
        if not lname or not rname:
            return
        ltoks = _ident_tokens(lname)
        rtoks = _ident_tokens(rname)
        l_mask = bool(ltoks & _MASK_TOKENS)
        r_mask = bool(rtoks & _MASK_TOKENS)
        l_val = bool(ltoks & _VALUE_TOKENS)
        r_val = bool(rtoks & _VALUE_TOKENS)
        # Allow `observed_values * observed_mask` where one has a value token & the other has a mask token
        if (l_val and r_mask and not (l_mask and not l_val)) or (r_val and l_mask and not (r_mask and not r_val)):
            self._emit(
                "LL004",
                Severity.HIGH,
                node,
                (
                    f"Multiplying values by mask (`{lname} * {rname}`) hits IEEE-754 `NaN * 0.0 = NaN` "
                    "if masked slots contain NaN; use `np.where(mask, values, 0.0)` / `torch.where`."
                ),
                op_tag="mult_mask",
            )

    def visit_Call(self, node: ast.Call) -> None:
        fname = _name_of(node.func)
        kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}

        # LL001: rolling(..., center=True) — supports positional arg #2 AND suppresses window=1 / axis=1!
        if fname == "rolling":
            win_arg = node.args[0] if node.args else kw_map.get("window")
            center_arg = kw_map.get("center")
            if center_arg is None and len(node.args) >= 3:
                center_arg = node.args[2]
            is_win_one = win_arg is not None and _is_int_value(win_arg, 1)
            if _is_truthy_const(center_arg) and not is_win_one and not _is_col_axis(kw_map):
                self._emit(
                    "LL001",
                    Severity.CRITICAL,
                    node,
                    "Centered rolling window `rolling(..., center=True)` peeks into future observations (lookahead leakage).",
                    op_tag="rolling_center",
                )

        # LL002: .bfill(), .backfill(), .fillna(method="bfill"|"backfill"), .shift(-k), np.roll(x, -k)
        if fname in ("bfill", "backfill") and not _is_col_axis(kw_map):
            self._emit(
                "LL002",
                Severity.CRITICAL,
                node,
                f"Backward fill `.{fname}()` propagates future values into earlier timestamps (lookahead leakage).",
                op_tag=fname,
            )
        elif fname == "fillna" and not _is_col_axis(kw_map):
            meth = kw_map.get("method")
            if isinstance(meth, ast.Constant) and meth.value in ("bfill", "backfill"):
                self._emit(
                    "LL002",
                    Severity.CRITICAL,
                    node,
                    f"Backward fill `.fillna(method={meth.value!r})` leaks future values into historical timestamps.",
                    op_tag="fillna_bfill",
                )
        elif fname == "shift" and not _is_col_axis(kw_map):
            period_arg = node.args[0] if node.args else kw_map.get("periods")
            if period_arg is not None and _has_neg_period(period_arg):
                self._emit(
                    "LL002",
                    Severity.MEDIUM,
                    node,
                    "Negative `.shift(-k)` pulls future observations backward into the current row (verify label-only usage).",
                    op_tag="shift_neg",
                )
        elif fname == "roll":
            shift_arg = node.args[1] if len(node.args) >= 2 else kw_map.get("shift")
            if shift_arg is not None and _has_neg_period(shift_arg):
                self._emit(
                    "LL002",
                    Severity.HIGH,
                    node,
                    "`np.roll(..., -k)` shifts future observations into earlier indices (lookahead leakage).",
                    op_tag="np_roll_neg",
                )

        # LL003: merge_asof(direction="forward"|"nearest") or filtfilt / sosfiltfilt
        if fname == "merge_asof":
            direction = kw_map.get("direction")
            if isinstance(direction, ast.Constant) and direction.value in ("forward", "nearest"):
                self._emit(
                    "LL003",
                    Severity.CRITICAL,
                    node,
                    f"`merge_asof(..., direction={direction.value!r})` matches future records; use `direction='backward'`.",
                    op_tag="merge_asof",
                )
        elif fname in ("filtfilt", "sosfiltfilt"):
            self._emit(
                "LL003",
                Severity.HIGH,
                node,
                f"Zero-phase bidirectional filter `{fname}(...)` runs forward and backward across the full series (non-causal).",
                op_tag=fname,
            )

        # LL004 functional form: torch.mul(values, mask) / np.multiply(values, mask)
        if fname in ("mul", "multiply") and len(node.args) >= 2:
            self._check_mask_mult(node.args[0], node.args[1], node)

        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Mult):
            self._check_mask_mult(node.left, node.right, node)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.op, ast.Mult):
            self._check_mask_mult(node.target, node.value, node)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        # LL006: patched_masks[..., -1] OR patched_masks[:, :, -1]
        recv = (_name_of(node.value) or "").lower()
        if "patch" in recv and "mask" in recv:
            if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) >= 2:
                leading = node.slice.elts[:-1]
                last = node.slice.elts[-1]
                leading_all_open = all(
                    (isinstance(e, ast.Constant) and e.value is Ellipsis)
                    or (isinstance(e, ast.Slice) and e.lower is None and e.upper is None and e.step is None)
                    for e in leading
                )
                if leading_all_open and _is_int_value(last, -1):
                    self._emit(
                        "LL006",
                        Severity.HIGH,
                        node,
                        (
                            f"`{recv}[..., -1]` reduces an entire patch mask to its final step only; "
                            "use `.all(dim=-1)` or `.any(dim=-1)` explicitly."
                        ),
                        op_tag="patch_mask_last",
                    )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        # Cross-method LL005: one method clamps scale via where/clamp, another multiplies by raw `scale`!
        has_clamped_scale = False
        raw_scale_mults: list[ast.AST] = []
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_nodes = _walk_without_nested_scopes(stmt)
                for sub in local_nodes:
                    if isinstance(sub, (ast.Assign, ast.AnnAssign)):
                        val = sub.value
                        if val is not None and _contains_scale_clamp(val):
                            has_clamped_scale = True
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                        if (_name_of(sub.left) or "").lower() == "scale" or (_name_of(sub.right) or "").lower() == "scale":
                            raw_scale_mults.append(sub)
        if has_clamped_scale and raw_scale_mults:
            for mult_node in raw_scale_mults:
                self._emit(
                    "LL005",
                    Severity.CRITICAL,
                    mult_node,
                    (
                        f"Class `{node.name}` clamps forward scaling via `where/clamp` on `scale` "
                        "but multiplies by raw `scale` in denormalization (causes 1e6x sub-tolerance round-trip collapse)."
                    ),
                    op_tag="revin_asym",
                )
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._inspect_function(node)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._inspect_function(node)
        self.generic_visit(node)

    def _inspect_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        local_nodes = _walk_without_nested_scopes(node)

        # LL005: Intra-function asymmetric RevIN clamp (`where(scale < ...)` + `* scale`)
        has_clamped_scale = False
        raw_scale_mult_node: ast.AST | None = None
        for sub in local_nodes:
            if isinstance(sub, (ast.Assign, ast.AnnAssign)) and sub.value is not None:
                if _contains_scale_clamp(sub.value):
                    has_clamped_scale = True
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                if (_name_of(sub.left) or "").lower() == "scale" or (_name_of(sub.right) or "").lower() == "scale":
                    raw_scale_mult_node = sub
        if has_clamped_scale and raw_scale_mult_node is not None:
            self._emit(
                "LL005",
                Severity.CRITICAL,
                raw_scale_mult_node,
                (
                    f"Function `{node.name}` clamps forward scaling via `where/clamp` on `scale` "
                    "but multiplies by raw `scale` in reverse denormalization (causes 1e6x sub-tolerance collapse)."
                ),
                op_tag="revin_asym",
            )

        # LL007: Global `.fit_transform()` BEFORE earliest real dataset split (uses (line, col) order!)
        earliest_fit: tuple[int, int, ast.AST] | None = None
        earliest_split: tuple[int, int] | None = None
        for sub in local_nodes:
            if isinstance(sub, ast.Call):
                cname = (_name_of(sub.func) or "").lower()
                pos = (getattr(sub, "lineno", 0), getattr(sub, "col_offset", 0))
                if cname == "fit_transform":
                    if earliest_fit is None or pos < (earliest_fit[0], earliest_fit[1]):
                        earliest_fit = (pos[0], pos[1], sub)
                elif cname in _REAL_SPLITTER_NAMES:
                    if earliest_split is None or pos < earliest_split:
                        earliest_split = pos
        if earliest_fit is not None and earliest_split is not None and (earliest_fit[0], earliest_fit[1]) < earliest_split:
            self._emit(
                "LL007",
                Severity.CRITICAL,
                earliest_fit[2],
                (
                    f"Global `.fit_transform()` at line {earliest_fit[0]} precedes dataset split at line {earliest_split[0]}; "
                    "future test-period statistics leak into training features."
                ),
                op_tag="fit_before_split",
            )


def lint_source(source: str, path: str = "<string>") -> list[LintFinding]:
    """Statically lint Python source code without executing it."""
    clean_src = source.lstrip("\ufeff")
    lines = _LINE_SPLIT_RE.split(clean_src)
    try:
        tree = ast.parse(clean_src, filename=path)
    except (SyntaxError, ValueError) as exc:
        lineno = getattr(exc, "lineno", None) or 1
        offset = getattr(exc, "offset", None) or 1
        msg = getattr(exc, "msg", None) or str(exc)
        return [
            LintFinding(
                rule_id="LL000",
                severity=Severity.HIGH,
                path=path,
                line=lineno,
                column=max(0, offset - 1),
                message=f"Parse error prevents AST temporal-leakage lint: {msg}",
                snippet=_line_snippet(lines, lineno),
            )
        ]
    visitor = _TemporalAstVisitor(path, lines)
    visitor.visit(tree)
    return sorted(visitor.findings, key=lambda f: (f.line, f.column, f.rule_id))


def _read_python_file(path: Path) -> str:
    try:
        with tokenize.open(str(path)) as fh:
            return fh.read()
    except (SyntaxError, UnicodeDecodeError, LookupError):
        return path.read_text(encoding="utf-8-sig", errors="replace")


def lint_path(target: str | Path) -> list[LintFinding]:
    """Lint a single Python file or recursively lint all `.py` files under a directory."""
    p = Path(target)
    if p.is_file():
        return lint_source(_read_python_file(p), path=str(p))
    if p.is_dir():
        findings: list[LintFinding] = []
        for py_file in sorted(p.rglob("*.py")):
            rel_parts = py_file.relative_to(p).parts
            if any(part in _SKIP_DIRS or (part.startswith(".") and part not in (".", "..")) for part in rel_parts):
                continue
            findings.extend(lint_source(_read_python_file(py_file), path=str(py_file)))
        return findings
    raise FileNotFoundError(f"Lint target does not exist: {target}")
