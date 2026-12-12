"""Concrete evaluation: does this one customer satisfy this product's rules?

This is the fast path and the one that explains itself rule by rule. The Z3 backend answers
the same question symbolically; the two are required to agree, and the test suite checks
that they do on boundary-heavy random customers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aegis.verify.policy import AllOf, AnyOf, Compare, Expr, Not, Policy


@dataclass(frozen=True)
class RuleResult:
    rule_id: str
    description: str
    passed: bool


@dataclass(frozen=True)
class Verdict:
    product_id: str
    policy: str
    eligible: bool
    results: tuple[RuleResult, ...]

    @property
    def failed(self) -> list[str]:
        return [r.rule_id for r in self.results if not r.passed]


def evaluate_expr(expr: Expr, customer: dict[str, Any]) -> bool:
    if isinstance(expr, AllOf):
        return all(evaluate_expr(i, customer) for i in expr.items)
    if isinstance(expr, AnyOf):
        return any(evaluate_expr(i, customer) for i in expr.items)
    if isinstance(expr, Not):
        return not evaluate_expr(expr.item, customer)
    return _compare(expr, customer[expr.attr])


def _compare(c: Compare, actual: Any) -> bool:
    op, value = c.op, c.value
    if op == "==":
        return actual == value
    if op == "!=":
        return actual != value
    if op == "<":
        return actual < value
    if op == "<=":
        return actual <= value
    if op == ">":
        return actual > value
    if op == ">=":
        return actual >= value
    if op == "in":
        return actual in value
    if op == "not_in":
        return actual not in value
    raise AssertionError(f"unhandled operator {op!r}")  # parse_expr rejects these


def evaluate(policy: Policy, product_id: str, customer: dict[str, Any]) -> Verdict:
    """Evaluate every rule (no short-circuit), so a refusal lists all the reasons at once."""
    policy.validate_customer(customer)
    results = tuple(
        RuleResult(rule.id, rule.description, evaluate_expr(rule.when, customer))
        for rule in policy.rules_for(product_id)
    )
    return Verdict(
        product_id=product_id,
        policy=policy.label,
        eligible=all(r.passed for r in results),
        results=results,
    )
