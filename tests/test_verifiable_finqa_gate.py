"""Tests for safe AST financial calculation verification & answer-masked determinacy."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from syntara import (
    FormulaVerificationError,
    VerifiableFinQAGate,
    evaluate_safe_formula,
)
from syntara.api import create_app


def test_verifiable_finqa_gate_passes_grounded_calculation() -> None:
    gate = VerifiableFinQAGate(max_rel_bps=5.0)
    res = gate.verify(
        formula="round((operating_income / revenue) * 100, 2)",
        ledger_vars={"operating_income": 231.0, "revenue": 1250.0},
        claimed_value=18.48,
        source_context=("Q4 Filing: revenue was 1,250 and operating income reached 231.0 million."),
    )
    assert res.passed is True
    assert res.computed_value == pytest.approx(18.48)
    assert res.answer_masked_determinate is True
    assert res.failure_reason is None


def test_answer_masking_catches_context_leakage_and_arithmetic_drift() -> None:
    gate = VerifiableFinQAGate(max_rel_bps=5.0)
    # Here net_debt equals 400 (same as claimed_value!) and only the number 400 appears
    # as the answer in context without grounding debt_total or cash_balance.
    leaked = gate.verify(
        formula="debt_total - cash_balance",
        ledger_vars={"debt_total": 650.0, "cash_balance": 250.0},
        claimed_value=400.0,
        source_context="Management reported net leverage figure of 400 million.",
    )
    assert leaked.passed is False
    assert leaked.answer_masked_determinate is False
    assert set(leaked.missing_context_vars) == {"cash_balance", "debt_total"}
    assert leaked.failure_reason is not None
    assert leaked.failure_reason.startswith("indeterminate_masked_context:")

    drift = gate.verify(
        formula="(ebitda - capex) / revenue",
        ledger_vars={"ebitda": 320.0, "capex": 70.0, "revenue": 1000.0},
        claimed_value=0.29,
        source_context="Ledger: ebitda 320, capex 70, revenue 1,000.",
    )
    assert drift.passed is False
    assert drift.failure_reason is not None
    assert drift.failure_reason.startswith("arithmetic_mismatch_bps:")


def test_safe_ast_operators_and_rejections() -> None:
    val, refs = evaluate_safe_formula(
        "max(abs(-x), min(y, +z)) + round(w) + (p ** 2)",
        {"x": 12.0, "y": 15.0, "z": 10.0, "w": 3.6, "p": 2.0},
    )
    assert val == pytest.approx(20.0)
    assert refs == ("p", "w", "x", "y", "z")

    for bad_expr in [
        "",
        "x + ",
        "unknown_var + 1",
        "x / 0",
        "x ** 20",
        "__import__('os').system('echo 1')",
        "round(x, 1, 2)",
        "round(x, ndigits=2)",
        "x // 2",
        "-True",
        "[x for x in (1, 2)]",
    ]:
        with pytest.raises(FormulaVerificationError):
            evaluate_safe_formula(bad_expr, {"x": 4.0})

    with pytest.raises(FormulaVerificationError):
        evaluate_safe_formula("x + 1", {"x": math.nan})

    gate = VerifiableFinQAGate()
    with pytest.raises(FormulaVerificationError):
        gate.verify(
            formula="1 + 2",
            ledger_vars={"x": 1.0},
            claimed_value=3.0,
            source_context="x is 1",
        )
    with pytest.raises(ValueError):
        VerifiableFinQAGate(max_rel_bps=-1.0)
    with pytest.raises(ValueError):
        gate.verify(
            formula="x + 1",
            ledger_vars={"x": 1.0},
            claimed_value=math.inf,
            source_context="x is 1",
        )


def test_finqa_verify_fastapi_endpoint() -> None:
    client = TestClient(create_app())
    ok = client.post(
        "/v1/finqa-verify",
        json={
            "formula": "(gross_profit / sales) * 100",
            "ledger_vars": {"gross_profit": 45.0, "sales": 150.0},
            "claimed_value": 30.0,
            "source_context": "Note 4: gross profit was 45.0 on sales of 150.",
        },
    )
    assert ok.status_code == 200
    assert ok.json()["passed"] is True

    bad = client.post(
        "/v1/finqa-verify",
        json={
            "formula": "sales / 0",
            "ledger_vars": {"sales": 150.0},
            "claimed_value": 0.0,
            "source_context": "sales 150",
        },
    )
    assert bad.status_code == 422
