"""Tests for TemporalPolicyOverrideAuditor (v1.3.0)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from syntara.api import create_app
from syntara.temporal_policy_override import (
    LedgerLineItem,
    PolicyRuleDirective,
    TemporalPolicyOverrideAuditor,
)


def test_temporal_policy_override_supersedes_baseline_and_ignores_rumors() -> None:
    auditor = TemporalPolicyOverrideAuditor()
    with pytest.raises(ValueError, match="directives"):
        auditor.reconcile(directives=[], line_items=[])
    with pytest.raises(ValueError, match="line_items"):
        auditor.reconcile(
            directives=[PolicyRuleDirective("R1", "hotel", 250.0, "2026-01-01", None, "baseline_handbook")],
            line_items=[],
        )
    with pytest.raises(ValueError, match="max_amount_usd"):
        auditor.reconcile(
            directives=[PolicyRuleDirective("R1", "hotel", -10.0, "2026-01-01", None, "baseline_handbook")],
            line_items=[LedgerLineItem("L1", "hotel", 100.0, "2026-06-01")],
        )
    with pytest.raises(ValueError, match="non-empty"):
        auditor.reconcile(
            directives=[PolicyRuleDirective("R1", "  ", 100.0, "2026-01-01", None, "baseline_handbook")],
            line_items=[LedgerLineItem("L1", "hotel", 100.0, "2026-06-01")],
        )
    with pytest.raises(ValueError, match="submitted_amount_usd"):
        auditor.reconcile(
            directives=[PolicyRuleDirective("R1", "hotel", 100.0, "2026-01-01", None, "baseline_handbook")],
            line_items=[LedgerLineItem("L1", "hotel", -5.0, "2026-06-01")],
        )

    directives = [
        PolicyRuleDirective(
            rule_id="HB-HOTEL",
            category="hotel",
            max_amount_usd=250.0,
            effective_from_iso="2026-01-01",
            effective_until_iso=None,
            authority="baseline_handbook",
        ),
        PolicyRuleDirective(
            rule_id="EXEC-HOTEL-CONF",
            category="hotel",
            max_amount_usd=400.0,
            effective_from_iso="2026-12-01",
            effective_until_iso="2026-12-10",
            authority="signed_executive_override",
            approver_id="VP-FIN-09",
        ),
        PolicyRuleDirective(
            rule_id="UNSIGNED-EXEC",
            category="hotel",
            max_amount_usd=900.0,
            effective_from_iso="2026-12-01",
            effective_until_iso=None,
            authority="signed_executive_override",
            approver_id="   ",
        ),
        PolicyRuleDirective(
            rule_id="SLACK-RUMOR-1",
            category="hotel",
            max_amount_usd=600.0,
            effective_from_iso="2026-01-01",
            effective_until_iso=None,
            authority="unverified_peer_rumor",
        ),
    ]
    items = [
        LedgerLineItem("L1", "hotel", 380.0, "2026-12-05"),  # inside exec override window -> 380 approved
        LedgerLineItem("L2", "hotel", 380.0, "2026-12-15"),  # outside override window -> capped at 250
        LedgerLineItem("L3", "charter_jet", 1200.0, "2026-12-05"),  # unapproved category -> 0
    ]

    rep = auditor.reconcile(directives=directives, line_items=items)
    assert rep.ignored_peer_rumor_rules == ("SLACK-RUMOR-1", "UNSIGNED-EXEC")
    assert rep.total_submitted_usd == 1960.0
    assert rep.total_approved_usd == 630.0
    assert rep.total_disallowed_usd == 1330.0
    assert rep.reconciled_lines[0].verdict == "APPROVED"
    assert rep.reconciled_lines[1].verdict == "CAPPED_PARTIAL"
    assert rep.reconciled_lines[2].verdict == "REJECTED_UNAPPROVED_CATEGORY"


def test_fastapi_policy_reconcile_endpoint() -> None:
    client = TestClient(create_app())
    r = client.post(
        "/v1/policy-reconcile",
        json={
            "directives": [
                {
                    "rule_id": "HB-MEAL",
                    "category": "meals",
                    "max_amount_usd": 75.0,
                    "effective_from_iso": "2026-01-01",
                    "authority": "baseline_handbook",
                }
            ],
            "line_items": [
                {
                    "line_id": "M-1",
                    "category": "meals",
                    "submitted_amount_usd": 90.0,
                    "incurred_at_iso": "2026-12-09",
                }
            ],
        },
    )
    assert r.status_code == 200
    assert r.json()["total_approved_usd"] == 75.0
    assert r.json()["total_disallowed_usd"] == 15.0

    bad = client.post("/v1/policy-reconcile", json={"directives": [], "line_items": []})
    assert bad.status_code == 422
