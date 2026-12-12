"""Symbolic analysis of eligibility policies with the Z3 SMT solver.

The evaluator answers "is this customer eligible?". The questions here are about *every*
customer the schema allows, which no finite test set can answer:

- verify_decision   Does an agent's eligible / not-eligible claim match the policy?
                    (Cross-checked against the evaluator: two engines, one answer.)
- find_conflicts    Can anyone qualify for this product at all? Is a rule impossible,
                    always true, or implied by the others? Unsat cores name the culprits.
- check_claim       The agent said "eligible because X". Does X actually imply
                    eligibility? If not, here is a customer who satisfies X and is refused.
- diff_policies     What does a policy change do? A concrete customer who gains or loses
                    eligibility between two versions, or proof that nobody does.

What a result means is bounded by the model: "proved" is relative to the declared schema
and rules, not to the real world. A missing rule is not something a solver can find.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import z3

from aegis.verify.evaluator import Verdict, evaluate
from aegis.verify.policy import (
    AllOf,
    AnyOf,
    Compare,
    Expr,
    Not,
    Policy,
    PolicyError,
    Rule,
)

# A single check on this policy size takes milliseconds; the timeout only guards against
# a future pathological policy hanging a request.
TIMEOUT_MS = 5_000


class SolverUnknown(RuntimeError):
    """Z3 returned unknown (timeout or resource limit): no verdict either way."""


class EngineMismatch(RuntimeError):
    """The evaluator and Z3 disagree. Always a bug in one of them, never a policy outcome."""


# --- Compilation -------------------------------------------------------------------------


class Compiler:
    """Maps a policy's schema and rules onto Z3 terms.

    Ints become Z3 Ints with their declared bounds; bools become Bools; enums become Ints
    over 0..n-1, which keeps models easy to decode. Variables are named after attributes,
    so two compilers over the same schema share variables — diff_policies relies on that.
    """

    def __init__(self, policy: Policy):
        self.policy = policy
        self.vars: dict[str, z3.ExprRef] = {}
        for name, attribute in policy.attributes.items():
            self.vars[name] = z3.Bool(name) if attribute.type == "bool" else z3.Int(name)

    def domain(self) -> list[z3.BoolRef]:
        constraints = []
        for name, attribute in self.policy.attributes.items():
            var = self.vars[name]
            if attribute.type == "int":
                constraints += [var >= attribute.min, var <= attribute.max]
            elif attribute.type == "enum":
                constraints += [var >= 0, var < len(attribute.values)]
        return constraints

    def compile(self, expr: Expr) -> z3.BoolRef:
        if isinstance(expr, AllOf):
            return z3.And(*[self.compile(i) for i in expr.items])
        if isinstance(expr, AnyOf):
            return z3.Or(*[self.compile(i) for i in expr.items])
        if isinstance(expr, Not):
            return z3.Not(self.compile(expr.item))
        return self._compare(expr)

    def _compare(self, c: Compare) -> z3.BoolRef:
        var = self.vars[c.attr]
        if c.op in ("in", "not_in"):
            member = z3.Or(*[var == self._literal(c.attr, v) for v in c.value])
            return member if c.op == "in" else z3.Not(member)
        value = self._literal(c.attr, c.value)
        return {
            "==": lambda: var == value,
            "!=": lambda: var != value,
            "<": lambda: var < value,
            "<=": lambda: var <= value,
            ">": lambda: var > value,
            ">=": lambda: var >= value,
        }[c.op]()

    def _literal(self, attr: str, value: Any) -> Any:
        attribute = self.policy.attributes[attr]
        if attribute.type == "enum":
            return attribute.values.index(value)
        return value

    def rule(self, rule: Rule) -> z3.BoolRef:
        return self.compile(rule.when)

    def eligible(self, product_id: str) -> z3.BoolRef:
        return z3.And(*[self.rule(r) for r in self.policy.rules_for(product_id)])

    def customer(self, customer: dict[str, Any]) -> list[z3.BoolRef]:
        """Pin every variable to this customer's values."""
        self.policy.validate_customer(customer)
        return [self.vars[name] == self._literal(name, customer[name]) for name in self.vars]

    def decode(self, model: z3.ModelRef) -> dict[str, Any]:
        """A model as a customer record in the policy's own vocabulary."""
        customer: dict[str, Any] = {}
        for name, attribute in self.policy.attributes.items():
            value = model.eval(self.vars[name], model_completion=True)
            if attribute.type == "bool":
                customer[name] = z3.is_true(value)
            elif attribute.type == "int":
                customer[name] = value.as_long()
            else:
                customer[name] = attribute.values[value.as_long()]
        return customer


def _solver() -> z3.Solver:
    s = z3.Solver()
    s.set("timeout", TIMEOUT_MS)
    return s


def _check(s: z3.Solver) -> bool:
    result = s.check()
    if result == z3.unknown:
        raise SolverUnknown(s.reason_unknown())
    return result == z3.sat


# --- Decision verification ---------------------------------------------------------------


@dataclass(frozen=True)
class DecisionCheck:
    product_id: str
    policy: str
    claimed_eligible: bool
    actual_eligible: bool
    verdict: Verdict

    @property
    def status(self) -> Literal["confirmed", "refuted"]:
        return "confirmed" if self.claimed_eligible == self.actual_eligible else "refuted"


def verify_decision(
    policy: Policy, product_id: str, customer: dict[str, Any], claimed_eligible: bool
) -> DecisionCheck:
    """Check one agent decision, with both engines, and refuse to answer if they disagree."""
    verdict = evaluate(policy, product_id, customer)

    c = Compiler(policy)
    s = _solver()
    s.add(c.domain())
    s.add(c.customer(customer))
    s.add(c.eligible(product_id))
    symbolic = _check(s)

    if symbolic != verdict.eligible:
        raise EngineMismatch(
            f"{policy.label} {product_id}: evaluator={verdict.eligible} z3={symbolic} "
            f"for {customer}"
        )
    return DecisionCheck(product_id, policy.label, claimed_eligible, verdict.eligible, verdict)


# --- Policy conflict detection -----------------------------------------------------------

FindingKind = Literal["unreachable_product", "impossible_rule", "vacuous_rule", "redundant_rule"]


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    product_id: str | None  # None for a global rule
    rule_ids: tuple[str, ...]
    message: str

    @property
    def severity(self) -> Literal["error", "warning"]:
        return "warning" if self.kind in ("vacuous_rule", "redundant_rule") else "error"


def find_conflicts(policy: Policy) -> list[Finding]:
    """Static analysis of a policy pack. An empty list means no defect of these four kinds.

    - unreachable_product  no customer in the schema satisfies all of the product's rules;
                           rule_ids is a minimised unsat core — the rules that clash.
    - impossible_rule      a single rule no customer can satisfy.
    - vacuous_rule         a single rule every customer satisfies; it filters nothing.
    - redundant_rule       a product rule implied by the product's other rules.
    """
    c = Compiler(policy)
    findings: list[Finding] = []

    def satisfiable(*constraints: z3.BoolRef) -> bool:
        s = _solver()
        s.add(c.domain())
        s.add(*constraints)
        return _check(s)

    def single_rule_findings(rule: Rule, product_id: str | None) -> list[Finding]:
        term = c.rule(rule)
        where = product_id or "global"
        if not satisfiable(term):
            return [
                Finding(
                    "impossible_rule",
                    product_id,
                    (rule.id,),
                    f"{where}: no customer can satisfy '{rule.id}'",
                )
            ]
        if not satisfiable(z3.Not(term)):
            return [
                Finding(
                    "vacuous_rule",
                    product_id,
                    (rule.id,),
                    f"{where}: every customer satisfies '{rule.id}'",
                )
            ]
        return []

    for rule in policy.global_rules:
        findings += single_rule_findings(rule, None)

    for product_id, product in policy.products.items():
        for rule in product.rules:
            findings += single_rule_findings(rule, product_id)

        core = _unsat_core(c, policy.rules_for(product_id))
        if core is not None:
            findings.append(
                Finding(
                    "unreachable_product",
                    product_id,
                    core,
                    f"{product_id}: no customer is eligible; conflicting rules: {', '.join(core)}",
                )
            )
            continue  # every rule is trivially "implied" by a contradiction

        flagged = {f.rule_ids[0] for f in findings if f.product_id == product_id}
        all_rules = policy.rules_for(product_id)
        for rule in product.rules:
            if rule.id in flagged:
                continue
            others = [c.rule(r) for r in all_rules if r.id != rule.id]
            if not satisfiable(*others, z3.Not(c.rule(rule))):
                findings.append(
                    Finding(
                        "redundant_rule",
                        product_id,
                        (rule.id,),
                        f"{product_id}: '{rule.id}' is implied by the product's other rules",
                    )
                )
    return findings


def _unsat_core(c: Compiler, rules: tuple[Rule, ...]) -> tuple[str, ...] | None:
    """None if the rules are jointly satisfiable, else the (minimised) clashing rule ids."""
    s = _solver()
    s.set("core.minimize", True)
    s.add(c.domain())
    for rule in rules:
        s.assert_and_track(c.rule(rule), z3.Bool(f"__rule__{rule.id}"))
    if _check(s):
        return None
    tracked = {str(lit).removeprefix("__rule__") for lit in s.unsat_core()}
    return tuple(r.id for r in rules if r.id in tracked)


# --- Claim checking (counterexamples) ----------------------------------------------------


@dataclass(frozen=True)
class ClaimCheck:
    product_id: str
    policy: str
    holds: bool
    counterexample: dict[str, Any] | None
    failed_rules: tuple[str, ...]  # rules the counterexample breaks


def check_claim(policy: Policy, product_id: str, reasons: Expr) -> ClaimCheck:
    """Is `reasons` sufficient for eligibility, for every customer in the schema?

    An agent that says "eligible because you are over 18 and own a car" is asserting
    reasons ⇒ eligible. The solver looks for a customer where the reasons hold and the
    product is still refused. Finding one means the explanation is incomplete — the agent
    left out a condition — even if its verdict for this particular customer was right.
    """
    c = Compiler(policy)
    s = _solver()
    s.add(c.domain())
    s.add(c.compile(reasons))
    s.add(z3.Not(c.eligible(product_id)))
    if not _check(s):
        return ClaimCheck(product_id, policy.label, True, None, ())

    counterexample = c.decode(s.model())
    verdict = evaluate(policy, product_id, counterexample)
    return ClaimCheck(product_id, policy.label, False, counterexample, tuple(verdict.failed))


# --- Policy diff -------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyDiff:
    product_id: str
    old: str
    new: str
    newly_eligible: dict[str, Any] | None  # a customer refused by old, accepted by new
    newly_ineligible: dict[str, Any] | None  # a customer accepted by old, refused by new

    @property
    def changed(self) -> bool:
        return self.newly_eligible is not None or self.newly_ineligible is not None


def diff_policies(old: Policy, new: Policy, product_id: str) -> PolicyDiff:
    """Witnesses for how a policy change moves eligibility for one product.

    Both versions must share the customer schema, so a witness means the same customer
    under both. A schema change is a migration, not a diff.
    """
    if old.attributes != new.attributes:
        raise PolicyError(f"{old.label} and {new.label} declare different customer schemas")

    c_old, c_new = Compiler(old), Compiler(new)
    before, after = c_old.eligible(product_id), c_new.eligible(product_id)

    def witness(*constraints: z3.BoolRef) -> dict[str, Any] | None:
        s = _solver()
        s.add(c_new.domain())
        s.add(*constraints)
        return c_new.decode(s.model()) if _check(s) else None

    return PolicyDiff(
        product_id=product_id,
        old=old.label,
        new=new.label,
        newly_eligible=witness(z3.Not(before), after),
        newly_ineligible=witness(before, z3.Not(after)),
    )
