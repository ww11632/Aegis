"""Deterministic verification of eligibility decisions.

The guardrails check what a reply *says*; this package checks whether the decision behind
it is *right* under a versioned, declarative policy — for one customer (evaluator), and for
every customer the schema allows (Z3).
"""

from aegis.verify.evaluator import RuleResult, Verdict, evaluate
from aegis.verify.policy import (
    Attribute,
    Expr,
    Policy,
    PolicyError,
    Rule,
    expr_to_dict,
    load_policy,
    parse_expr,
    parse_policy,
)
from aegis.verify.solver import (
    ClaimCheck,
    DecisionCheck,
    EngineMismatch,
    Finding,
    PolicyDiff,
    SolverUnknown,
    check_claim,
    diff_policies,
    find_conflicts,
    verify_decision,
)

__all__ = [
    "Attribute",
    "ClaimCheck",
    "DecisionCheck",
    "EngineMismatch",
    "Expr",
    "Finding",
    "Policy",
    "PolicyDiff",
    "PolicyError",
    "Rule",
    "RuleResult",
    "SolverUnknown",
    "Verdict",
    "check_claim",
    "diff_policies",
    "evaluate",
    "expr_to_dict",
    "find_conflicts",
    "load_policy",
    "parse_expr",
    "parse_policy",
    "verify_decision",
]
