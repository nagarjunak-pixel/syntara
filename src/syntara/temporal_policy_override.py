"""Temporal Policy-Override Expense & ERP Quoting Reconciler (v1.3.0).

Enterprise expense-audit and ERP-quoting agents frequently encounter multiple conflicting rules
in a context bundle: a baseline handbook cap, a timestamped signed executive/VP policy override,
and informal peer Slack/email rumors claiming higher limits without authorization.

``TemporalPolicyOverrideAuditor`` deterministically resolves effective category caps at each
line-item transaction timestamp, rejects unverified peer rumors, and emits an auditable
before/after reconciliation ledger.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

SourceAuthority = Literal["baseline_handbook", "signed_executive_override", "unverified_peer_rumor"]
LineVerdict = Literal["APPROVED", "CAPPED_PARTIAL", "REJECTED_UNAPPROVED_CATEGORY"]


@dataclass(frozen=True)
class PolicyRuleDirective:
    """Timestamped expense or quoting limit rule from an authority or chat source."""

    rule_id: str
    category: str
    max_amount_usd: float
    effective_from_iso: str
    effective_until_iso: str | None
    authority: SourceAuthority
    approver_id: str = ""


@dataclass(frozen=True)
class LedgerLineItem:
    """Single expense receipt or supplier quote line item requiring policy reconciliation."""

    line_id: str
    category: str
    submitted_amount_usd: float
    incurred_at_iso: str


@dataclass(frozen=True)
class ReconciledLineAudit:
    """Auditable before/after reconciliation row for a single line item."""

    line_id: str
    category: str
    incurred_at_iso: str
    submitted_amount_usd: float
    applied_rule_id: str | None
    effective_cap_usd: float
    approved_amount_usd: float
    disallowed_variance_usd: float
    verdict: LineVerdict


@dataclass(frozen=True)
class PolicyReconciliationReport:
    """Aggregate reconciliation summary with ignored rumor accounting."""

    total_lines: int
    ignored_peer_rumor_rules: tuple[str, ...]
    total_submitted_usd: float
    total_approved_usd: float
    total_disallowed_usd: float
    reconciled_lines: tuple[ReconciledLineAudit, ...]


class TemporalPolicyOverrideAuditor:
    """Resolves baseline vs signed executive overrides while rejecting unverified peer rumors."""

    def reconcile(
        self,
        *,
        directives: Sequence[PolicyRuleDirective],
        line_items: Sequence[LedgerLineItem],
    ) -> PolicyReconciliationReport:
        if not directives:
            raise ValueError("directives must contain at least one PolicyRuleDirective")
        if not line_items:
            raise ValueError("line_items must contain at least one LedgerLineItem")

        ignored_rumors: list[str] = []
        valid_rules: list[PolicyRuleDirective] = []

        for d in directives:
            if d.max_amount_usd < 0.0:
                raise ValueError("max_amount_usd must be >= 0")
            if not d.category.strip() or not d.effective_from_iso.strip():
                raise ValueError("directive category and effective_from_iso must be non-empty")
            if d.authority == "unverified_peer_rumor":
                ignored_rumors.append(d.rule_id)
                continue
            if d.authority == "signed_executive_override" and not d.approver_id.strip():
                # Unsigned override without a named executive approver is treated as unverified
                ignored_rumors.append(d.rule_id)
                continue
            valid_rules.append(d)

        rows: list[ReconciledLineAudit] = []
        tot_sub = 0.0
        tot_app = 0.0

        for item in line_items:
            if item.submitted_amount_usd < 0.0:
                raise ValueError("submitted_amount_usd must be >= 0")
            cat = item.category.strip().lower()
            ts = item.incurred_at_iso.strip()
            tot_sub += item.submitted_amount_usd

            matching = [
                r
                for r in valid_rules
                if r.category.strip().lower() == cat
                and r.effective_from_iso <= ts
                and (r.effective_until_iso is None or ts <= r.effective_until_iso)
            ]

            if not matching:
                rows.append(
                    ReconciledLineAudit(
                        line_id=item.line_id,
                        category=cat,
                        incurred_at_iso=ts,
                        submitted_amount_usd=round(item.submitted_amount_usd, 2),
                        applied_rule_id=None,
                        effective_cap_usd=0.0,
                        approved_amount_usd=0.0,
                        disallowed_variance_usd=round(item.submitted_amount_usd, 2),
                        verdict="REJECTED_UNAPPROVED_CATEGORY",
                    )
                )
                continue

            # Signed executive override supersedes baseline handbook; ties break by latest effective_from_iso
            matching.sort(
                key=lambda r: (
                    1 if r.authority == "signed_executive_override" else 0,
                    r.effective_from_iso,
                    r.rule_id,
                ),
                reverse=True,
            )
            chosen = matching[0]
            cap = round(chosen.max_amount_usd, 2)
            approved = round(min(item.submitted_amount_usd, cap), 2)
            variance = round(max(0.0, item.submitted_amount_usd - approved), 2)
            tot_app += approved

            rows.append(
                ReconciledLineAudit(
                    line_id=item.line_id,
                    category=cat,
                    incurred_at_iso=ts,
                    submitted_amount_usd=round(item.submitted_amount_usd, 2),
                    applied_rule_id=chosen.rule_id,
                    effective_cap_usd=cap,
                    approved_amount_usd=approved,
                    disallowed_variance_usd=variance,
                    verdict="APPROVED" if variance == 0.0 else "CAPPED_PARTIAL",
                )
            )

        tot_sub_r = round(tot_sub, 2)
        tot_app_r = round(tot_app, 2)
        return PolicyReconciliationReport(
            total_lines=len(rows),
            ignored_peer_rumor_rules=tuple(sorted(set(ignored_rumors))),
            total_submitted_usd=tot_sub_r,
            total_approved_usd=tot_app_r,
            total_disallowed_usd=round(max(0.0, tot_sub_r - tot_app_r), 2),
            reconciled_lines=tuple(rows),
        )
