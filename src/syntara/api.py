"""FastAPI service: compile constraints and run constrained generation on the demo model."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from syntara import __version__
from syntara.corpus import demo_bundle
from syntara.cost_matrix import CostMatrixDecisionHead
from syntara.decode import Constraint, Generation, generate, score_choices
from syntara.earley import GrammarConstraint, GrammarError
from syntara.index import RegexConstraint
from syntara.lm import NGramLM
from syntara.regex import RegexError, compile_regex
from syntara.schema import SchemaError, schema_to_regex, validate_text
from syntara.temporal_policy_override import (
    LedgerLineItem,
    PolicyRuleDirective,
    SourceAuthority,
    TemporalPolicyOverrideAuditor,
)
from syntara.tokenizer import Vocabulary
from syntara.verifiable_finqa_gate import FormulaVerificationError, VerifiableFinQAGate


class ConstraintSpec(BaseModel):
    """Exactly one of ``json_schema``, ``regex``, ``grammar`` or ``choices``."""

    json_schema: dict[str, Any] | None = None
    regex: str | None = None
    grammar: str | None = None
    choices: list[str] | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> ConstraintSpec:
        given = [x for x in (self.json_schema, self.regex, self.grammar, self.choices) if x is not None]
        if len(given) != 1:
            raise ValueError("provide exactly one of json_schema, regex, grammar, choices")
        return self


class CompileResponse(BaseModel):
    kind: str
    regex: str | None
    dfa_states: int | None
    dfa_transitions: int | None
    grammar_rules: int | None


class GenerateRequest(ConstraintSpec):
    prompt: str = ""
    max_tokens: int = Field(default=96, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 0


class GenerateResponse(BaseModel):
    text: str
    finished: bool
    steps: int
    mean_allowed_fraction: float
    schema_valid: bool | None


class ScoreRequest(BaseModel):
    choices: list[str] = Field(min_length=1)
    prompt: str = ""


class ScoreItem(BaseModel):
    choice: str
    log_prob: float
    mean_log_prob: float


class CostDecisionRequest(BaseModel):
    outcome_probs: list[float] = Field(min_length=3, max_length=3)
    amount_usd: float = Field(ge=0.0)
    kl_weight: float = Field(default=50.0, gt=0.0)


class CostDecisionResponse(BaseModel):
    selected_action: str
    expected_loss_usd: float
    naive_argmax_action: str
    naive_expected_loss_usd: float
    expected_savings_usd: float
    kl_to_uniform_nats: float
    policy_distribution: list[float]


class FinQAVerifyRequest(BaseModel):
    formula: str = Field(min_length=1, max_length=512)
    ledger_vars: dict[str, float] = Field(min_length=1)
    claimed_value: float
    source_context: str = ""
    max_rel_bps: float = Field(default=5.0, ge=0.0)
    require_context_determinacy: bool = True


class PolicyDirectivePayload(BaseModel):
    rule_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    max_amount_usd: float = Field(ge=0.0)
    effective_from_iso: str = Field(min_length=1)
    effective_until_iso: str | None = None
    authority: SourceAuthority
    approver_id: str = ""


class LineItemPayload(BaseModel):
    line_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    submitted_amount_usd: float = Field(ge=0.0)
    incurred_at_iso: str = Field(min_length=1)


class PolicyReconcileRequest(BaseModel):
    directives: list[PolicyDirectivePayload]
    line_items: list[LineItemPayload]


class FinQAVerifyResponse(BaseModel):
    passed: bool
    computed_value: float
    claimed_value: float
    abs_error: float
    rel_error_bps: float
    referenced_vars: list[str]
    missing_context_vars: list[str]
    answer_masked_determinate: bool
    failure_reason: str | None


def _regex_for(spec: ConstraintSpec) -> str | None:
    if spec.json_schema is not None:
        return schema_to_regex(spec.json_schema)
    return spec.regex


def _run[S](
    lm: NGramLM,
    vocab: Vocabulary,
    constraint: Constraint[S],
    prompt: list[int],
    req: GenerateRequest,
) -> Generation:
    return generate(
        lm,
        vocab,
        constraint,
        prompt=prompt,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        seed=req.seed,
    )


def create_app() -> FastAPI:
    app = FastAPI(title="Syntara", version=__version__)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/v1/compile", response_model=CompileResponse)
    def compile_constraint(spec: ConstraintSpec) -> CompileResponse:
        try:
            if spec.grammar is not None:
                gc = GrammarConstraint(spec.grammar, demo_bundle().tokenizer.vocab)
                return CompileResponse(
                    kind="grammar",
                    regex=None,
                    dfa_states=None,
                    dfa_transitions=None,
                    grammar_rules=gc.grammar.num_rules,
                )
            if spec.choices is not None:
                rc = RegexConstraint.from_choices(spec.choices, demo_bundle().tokenizer.vocab)
                dfa = rc.index.dfa
                return CompileResponse(
                    kind="choices",
                    regex=None,
                    dfa_states=dfa.num_states,
                    dfa_transitions=dfa.num_transitions,
                    grammar_rules=None,
                )
            pattern = _regex_for(spec)
            assert pattern is not None
            dfa = compile_regex(pattern)
        except (RegexError, SchemaError, GrammarError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return CompileResponse(
            kind="json_schema" if spec.json_schema is not None else "regex",
            regex=pattern,
            dfa_states=dfa.num_states,
            dfa_transitions=dfa.num_transitions,
            grammar_rules=None,
        )

    @app.post("/v1/generate", response_model=GenerateResponse)
    def generate_endpoint(req: GenerateRequest) -> GenerateResponse:
        bundle = demo_bundle()
        vocab = bundle.tokenizer.vocab
        constraint: RegexConstraint | GrammarConstraint
        try:
            if req.grammar is not None:
                constraint = GrammarConstraint(req.grammar, vocab)
            elif req.choices is not None:
                constraint = RegexConstraint.from_choices(req.choices, vocab)
            else:
                pattern = _regex_for(req)
                assert pattern is not None
                constraint = RegexConstraint.from_regex(pattern, vocab)
        except (RegexError, SchemaError, GrammarError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        prompt = bundle.tokenizer.encode(req.prompt) if req.prompt else []
        if isinstance(constraint, GrammarConstraint):
            gen = _run(bundle.lm, vocab, constraint, prompt, req)
        else:
            gen = _run(bundle.lm, vocab, constraint, prompt, req)
        valid = validate_text(gen.text, req.json_schema) if req.json_schema is not None else None
        return GenerateResponse(
            text=gen.text,
            finished=gen.finished,
            steps=gen.steps,
            mean_allowed_fraction=gen.mean_allowed_fraction,
            schema_valid=valid,
        )

    @app.post("/v1/score", response_model=list[ScoreItem])
    def score_endpoint(req: ScoreRequest) -> list[ScoreItem]:
        bundle = demo_bundle()
        ranked = score_choices(bundle.lm, bundle.tokenizer, req.choices, req.prompt)
        return [
            ScoreItem(choice=s.choice, log_prob=s.log_prob, mean_log_prob=s.mean_log_prob) for s in ranked
        ]

    @app.post("/v1/decision", response_model=CostDecisionResponse)
    def decision_endpoint(req: CostDecisionRequest) -> CostDecisionResponse:
        head = CostMatrixDecisionHead.default_financial_audit_head(kl_weight=req.kl_weight)
        try:
            res = head.decide(req.outcome_probs, req.amount_usd)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return CostDecisionResponse(
            selected_action=res.selected_action,
            expected_loss_usd=res.expected_loss_usd,
            naive_argmax_action=res.naive_argmax_action,
            naive_expected_loss_usd=res.naive_expected_loss_usd,
            expected_savings_usd=res.expected_savings_usd,
            kl_to_uniform_nats=res.kl_to_uniform_nats,
            policy_distribution=list(res.policy_distribution),
        )

    @app.post("/v1/finqa-verify", response_model=FinQAVerifyResponse)
    def finqa_verify_endpoint(req: FinQAVerifyRequest) -> FinQAVerifyResponse:
        gate = VerifiableFinQAGate(max_rel_bps=req.max_rel_bps)
        try:
            res = gate.verify(
                formula=req.formula,
                ledger_vars=req.ledger_vars,
                claimed_value=req.claimed_value,
                source_context=req.source_context,
                require_context_determinacy=req.require_context_determinacy,
            )
        except (FormulaVerificationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return FinQAVerifyResponse(
            passed=res.passed,
            computed_value=res.computed_value,
            claimed_value=res.claimed_value,
            abs_error=res.abs_error,
            rel_error_bps=res.rel_error_bps,
            referenced_vars=list(res.referenced_vars),
            missing_context_vars=list(res.missing_context_vars),
            answer_masked_determinate=res.answer_masked_determinate,
            failure_reason=res.failure_reason,
        )

    @app.post("/v1/policy-reconcile")
    def policy_reconcile_endpoint(req: PolicyReconcileRequest) -> dict[str, Any]:
        auditor = TemporalPolicyOverrideAuditor()
        try:
            rep = auditor.reconcile(
                directives=[
                    PolicyRuleDirective(
                        rule_id=d.rule_id,
                        category=d.category,
                        max_amount_usd=d.max_amount_usd,
                        effective_from_iso=d.effective_from_iso,
                        effective_until_iso=d.effective_until_iso,
                        authority=d.authority,
                        approver_id=d.approver_id,
                    )
                    for d in req.directives
                ],
                line_items=[
                    LedgerLineItem(
                        line_id=li.line_id,
                        category=li.category,
                        submitted_amount_usd=li.submitted_amount_usd,
                        incurred_at_iso=li.incurred_at_iso,
                    )
                    for li in req.line_items
                ],
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "total_lines": rep.total_lines,
            "ignored_peer_rumor_rules": list(rep.ignored_peer_rumor_rules),
            "total_submitted_usd": rep.total_submitted_usd,
            "total_approved_usd": rep.total_approved_usd,
            "total_disallowed_usd": rep.total_disallowed_usd,
            "reconciled_lines": [
                {
                    "line_id": r.line_id,
                    "category": r.category,
                    "applied_rule_id": r.applied_rule_id,
                    "effective_cap_usd": r.effective_cap_usd,
                    "approved_amount_usd": r.approved_amount_usd,
                    "disallowed_variance_usd": r.disallowed_variance_usd,
                    "verdict": r.verdict,
                }
                for r in rep.reconciled_lines
            ],
        }

    return app
