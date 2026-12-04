"""Safe AST Financial Calculation Verifier & Answer-Masked Context Determinacy Gate.

Grounded in arXiv:2612.04322: prose-only LLM judges frequently approve plausible
financial narratives whose underlying arithmetic drifts or whose source context is
under-determined unless the target answer is masked during sufficiency verification.

``VerifiableFinQAGate`` enforces two deterministic checks without ``eval()``:
1. Safe AST evaluation over bounded arithmetic (``+``, ``-``, ``*``, ``/``, ``**``,
   ``abs``, ``round``, ``min``, ``max``) against named ledger variables.
2. Answer-masked context determinacy verification ensuring every referenced ledger
   input is present in the source passage after masking the claimed output figure.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from dataclasses import dataclass


class FormulaVerificationError(ValueError):
    """Raised when a financial formula uses disallowed syntax or unbound ledger symbols."""


@dataclass(frozen=True, slots=True)
class FinQAVerificationResult:
    """Outcome of deterministic AST calculation and answer-masked determinacy checks."""

    passed: bool
    computed_value: float
    claimed_value: float
    abs_error: float
    rel_error_bps: float
    referenced_vars: tuple[str, ...]
    missing_context_vars: tuple[str, ...]
    answer_masked_determinate: bool
    failure_reason: str | None


_ALLOWED_CALLS = {"abs", "round", "min", "max"}


def _eval_ast_node(node: ast.AST, ledger_vars: Mapping[str, float], referenced: set[str]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, ledger_vars, referenced)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    ):
        val = float(node.value)
        if not math.isfinite(val):
            raise FormulaVerificationError("non-finite numeric constant")
        return val
    if isinstance(node, ast.Name):
        if node.id not in ledger_vars:
            raise FormulaVerificationError(f"unbound ledger variable: {node.id}")
        referenced.add(node.id)
        val = float(ledger_vars[node.id])
        if not math.isfinite(val):
            raise FormulaVerificationError(f"non-finite ledger variable: {node.id}")
        return val
    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, ledger_vars, referenced)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise FormulaVerificationError("unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, ledger_vars, referenced)
        right = _eval_ast_node(node.right, ledger_vars, referenced)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if abs(right) < 1e-15:
                raise FormulaVerificationError("division by zero in financial formula")
            return left / right
        if isinstance(node.op, ast.Pow):
            if abs(right) > 12.0:
                raise FormulaVerificationError("exponent magnitude exceeds bound 12")
            res = float(left**right)
            if not math.isfinite(res):
                raise FormulaVerificationError("non-finite power result")
            return res
        raise FormulaVerificationError("unsupported binary operator")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_CALLS or node.keywords:
            raise FormulaVerificationError("disallowed function call in financial formula")
        fn_name = node.func.id
        args = [_eval_ast_node(arg, ledger_vars, referenced) for arg in node.args]
        if fn_name == "abs" and len(args) == 1:
            return abs(args[0])
        if fn_name == "round" and len(args) in (1, 2):
            return float(round(args[0], int(args[1]))) if len(args) == 2 else float(round(args[0]))
        if fn_name == "min" and len(args) >= 2:
            return min(args)
        if fn_name == "max" and len(args) >= 2:
            return max(args)
        raise FormulaVerificationError(f"invalid argument count for {fn_name}")
    raise FormulaVerificationError(f"disallowed AST construct: {type(node).__name__}")


def evaluate_safe_formula(formula: str, ledger_vars: Mapping[str, float]) -> tuple[float, tuple[str, ...]]:
    """Safely evaluate an arithmetic formula against ``ledger_vars`` without ``eval()``."""
    stripped = formula.strip()
    if not stripped or len(stripped) > 512:
        raise FormulaVerificationError("formula must be 1..512 characters")
    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise FormulaVerificationError(f"invalid formula syntax: {exc.msg}") from exc
    referenced: set[str] = set()
    value = _eval_ast_node(tree, ledger_vars, referenced)
    if not math.isfinite(value):
        raise FormulaVerificationError("formula evaluated to non-finite float")
    return value, tuple(sorted(referenced))


def _mask_answer_tokens(context_text: str, claimed_value: float) -> str:
    masked = context_text
    candidates = {
        f"{claimed_value}",
        f"{claimed_value:.2f}",
        f"{claimed_value:,.2f}",
        f"{claimed_value:.4f}",
    }
    if float(claimed_value).is_integer():
        iv = int(claimed_value)
        candidates.add(f"{iv}")
        candidates.add(f"{iv:,}")
    for token in sorted(candidates, key=len, reverse=True):
        masked = masked.replace(token, "[ANSWER_MASKED]")
    return masked


def _var_grounded_in_masked_context(var_name: str, val: float, masked_lower: str) -> bool:
    key_norm = var_name.lower().replace("_", " ")
    if var_name.lower() in masked_lower or key_norm in masked_lower:
        return True
    num_forms = {f"{val}", f"{val:.2f}", f"{val:,.2f}"}
    if float(val).is_integer():
        iv = int(val)
        num_forms.add(f"{iv}")
        num_forms.add(f"{iv:,}")
    return any(tok.lower() in masked_lower for tok in num_forms)


class VerifiableFinQAGate:
    """Enforces AST arithmetic tolerance and answer-masked context determinacy."""

    def __init__(self, *, max_rel_bps: float = 5.0, abs_tol: float = 1e-6) -> None:
        if max_rel_bps < 0.0 or abs_tol < 0.0:
            raise ValueError("tolerances must be non-negative")
        self.max_rel_bps = max_rel_bps
        self.abs_tol = abs_tol

    def verify(
        self,
        *,
        formula: str,
        ledger_vars: Mapping[str, float],
        claimed_value: float,
        source_context: str,
        require_context_determinacy: bool = True,
    ) -> FinQAVerificationResult:
        """Verify ``formula`` against ``claimed_value`` and answer-masked ``source_context``."""
        if not math.isfinite(claimed_value):
            raise ValueError("claimed_value must be finite")
        computed, referenced = evaluate_safe_formula(formula, ledger_vars)
        if not referenced:
            raise FormulaVerificationError("formula must reference at least one ledger variable")

        masked_lower = _mask_answer_tokens(source_context, claimed_value).lower()
        missing = tuple(
            var
            for var in referenced
            if not _var_grounded_in_masked_context(var, float(ledger_vars[var]), masked_lower)
        )
        determinate = len(missing) == 0

        abs_err = abs(computed - claimed_value)
        denom = max(abs(computed), 1e-9)
        rel_bps = (abs_err / denom) * 10_000.0
        math_ok = abs_err <= self.abs_tol or rel_bps <= self.max_rel_bps

        failure_reason: str | None = None
        if not math_ok:
            failure_reason = f"arithmetic_mismatch_bps:{rel_bps:.2f}"
        elif require_context_determinacy and not determinate:
            failure_reason = f"indeterminate_masked_context:{','.join(missing)}"

        return FinQAVerificationResult(
            passed=failure_reason is None,
            computed_value=round(computed, 8),
            claimed_value=claimed_value,
            abs_error=round(abs_err, 8),
            rel_error_bps=round(rel_bps, 4),
            referenced_vars=referenced,
            missing_context_vars=missing,
            answer_masked_determinate=determinate,
            failure_reason=failure_reason,
        )
