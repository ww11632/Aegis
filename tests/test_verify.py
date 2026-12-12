"""Verification engine: policy parsing, concrete evaluation, and Z3 analysis."""

import copy
import json
import random
from pathlib import Path

import pytest
import yaml

from aegis.verify import (
    PolicyError,
    check_claim,
    diff_policies,
    evaluate,
    find_conflicts,
    load_policy,
    parse_expr,
    parse_policy,
    verify_decision,
)
from aegis.verify.policy import AllOf, AnyOf, Compare, Not

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "data" / "policies" / "insurance-v1.yaml"


@pytest.fixture(scope="module")
def raw_policy() -> dict:
    return yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def policy():
    return load_policy(POLICY_PATH)


def customer(**overrides) -> dict:
    """A customer who qualifies for most products; override to break specific rules."""
    base = {
        "age": 35,
        "annual_income": 80_000,
        "claims_last_3y": 0,
        "risk_score": 30,
        "owns_home": True,
        "owns_vehicle": True,
        "kyc_verified": True,
        "sanctions_hit": False,
        "segment": "premium",
        "residency": "domestic",
    }
    return base | overrides


# --- The shipped policy ------------------------------------------------------------------


def test_policy_covers_exactly_the_product_catalog(policy):
    catalog = json.loads((ROOT / "data" / "product_catalog.json").read_text(encoding="utf-8"))

    assert set(policy.products) == {p["id"] for p in catalog}


def test_shipped_policy_has_no_conflicts(policy):
    # The policy's own regression test: every product reachable, no dead or redundant rule.
    assert find_conflicts(policy) == []


# --- Parsing -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,error",
    [
        ({"attr": "height", "op": ">=", "value": 1}, "unknown attribute"),
        ({"attr": "owns_home", "op": ">=", "value": True}, "does not apply"),
        ({"attr": "segment", "op": "==", "value": "gold"}, "not one of"),
        ({"attr": "age", "op": ">=", "value": "18"}, "compares with ints"),
        ({"attr": "age", "op": ">=", "value": True}, "compares with ints"),
        ({"attr": "segment", "op": "in", "value": []}, "non-empty list"),
        ({"all": []}, "non-empty list"),
        ({"attr": "age", "op": ">="}, "exactly attr, op, value"),
    ],
)
def test_malformed_rules_are_rejected_on_load(policy, raw, error):
    with pytest.raises(PolicyError, match=error):
        parse_expr(raw, policy.attributes)


def test_rule_id_shadowing_a_global_rule_is_rejected(raw_policy):
    raw = copy.deepcopy(raw_policy)
    raw["products"]["prod-008"]["rules"].append(
        {"id": "adult", "when": {"attr": "age", "op": ">=", "value": 21}}
    )

    with pytest.raises(PolicyError, match="shadow"):
        parse_policy(raw)


def test_customer_outside_schema_is_rejected(policy):
    with pytest.raises(PolicyError, match="above max"):
        evaluate(policy, "prod-001", customer(age=130))
    with pytest.raises(PolicyError, match="missing"):
        evaluate(policy, "prod-001", {"age": 30})


# --- Concrete evaluation -----------------------------------------------------------------


def test_eligible_customer_passes_every_rule(policy):
    verdict = evaluate(policy, "prod-004", customer())

    assert verdict.eligible
    assert verdict.failed == []
    assert verdict.policy == "aegis-insurance-eligibility@1.0"


def test_refusal_lists_every_failed_rule_not_just_the_first(policy):
    verdict = evaluate(
        policy, "prod-004", customer(kyc_verified=False, owns_home=False, residency="non_eu")
    )

    assert not verdict.eligible
    assert verdict.failed == ["kyc_complete", "home_owns_home", "home_residency"]


@pytest.mark.parametrize(
    "overrides,eligible",
    [
        ({"owns_home": False, "owns_vehicle": False}, False),  # no underlying policy
        ({"owns_home": False}, True),  # vehicle is enough
        ({"segment": "retail", "annual_income": 149_999}, False),
        ({"segment": "retail", "annual_income": 150_000}, True),  # income path, boundary
        ({"claims_last_3y": 2}, False),
    ],
)
def test_umbrella_any_of_conditions(policy, overrides, eligible):
    assert evaluate(policy, "prod-007", customer(**overrides)).eligible is eligible


# --- Decision verification ---------------------------------------------------------------


def test_correct_agent_decision_is_confirmed(policy):
    check = verify_decision(policy, "prod-002", customer(age=40), claimed_eligible=True)

    assert check.status == "confirmed"


def test_wrong_agent_decision_is_refuted_with_reasons(policy):
    # The agent recommends term life to a 60-year-old: the entry-age rule says no.
    check = verify_decision(policy, "prod-002", customer(age=60), claimed_eligible=True)

    assert check.status == "refuted"
    assert check.verdict.failed == ["term_max_entry_age"]


def _boundary_values(policy) -> dict[str, list]:
    """Per attribute: domain edges plus every threshold the rules mention, and ±1."""
    values = {
        name: (
            [a.min, a.max]
            if a.type == "int"
            else [True, False]
            if a.type == "bool"
            else list(a.values)
        )
        for name, a in policy.attributes.items()
    }

    def walk(expr):
        if isinstance(expr, (AllOf, AnyOf)):
            for item in expr.items:
                walk(item)
        elif isinstance(expr, Not):
            walk(expr.item)
        elif policy.attributes[expr.attr].type == "int":
            attribute = policy.attributes[expr.attr]
            literals = expr.value if isinstance(expr.value, tuple) else (expr.value,)
            for v in literals:
                values[expr.attr] += [
                    x for x in (v - 1, v, v + 1) if attribute.min <= x <= attribute.max
                ]

    for product_id in policy.products:
        for rule in policy.rules_for(product_id):
            walk(rule.when)
    return values


def test_evaluator_and_z3_agree_on_boundary_heavy_customers(policy):
    # The two engines are independent implementations of one semantics. verify_decision
    # raises EngineMismatch on any disagreement, so running it is the assertion.
    rng = random.Random(1234)
    values = _boundary_values(policy)
    for _ in range(150):
        c = {name: rng.choice(options) for name, options in values.items()}
        for product_id in policy.products:
            verify_decision(policy, product_id, c, claimed_eligible=True)


# --- Conflict detection ------------------------------------------------------------------


def _with_rules(raw_policy, product_id, rules):
    raw = copy.deepcopy(raw_policy)
    raw["products"][product_id]["rules"] += rules
    return parse_policy(raw)


def test_contradictory_rules_make_product_unreachable_and_core_names_them(raw_policy):
    # Someone adds a senior-only rule to a product capped at 55.
    policy = _with_rules(
        raw_policy,
        "prod-002",
        [
            {"id": "seniors_only", "when": {"attr": "age", "op": ">=", "value": 60}},
        ],
    )

    findings = find_conflicts(policy)

    assert [(f.kind, f.product_id, f.rule_ids) for f in findings] == [
        ("unreachable_product", "prod-002", ("term_max_entry_age", "seniors_only")),
    ]
    assert findings[0].severity == "error"


def test_contradiction_through_an_any_of_is_found(raw_policy):
    # Not visible rule by rule: each rule is satisfiable, only the combination is not.
    policy = _with_rules(
        raw_policy,
        "prod-007",
        [
            {
                "id": "no_assets",
                "when": {
                    "all": [
                        {"attr": "owns_home", "op": "==", "value": False},
                        {"attr": "owns_vehicle", "op": "==", "value": False},
                    ]
                },
            },
        ],
    )

    [finding] = find_conflicts(policy)

    assert finding.kind == "unreachable_product"
    assert set(finding.rule_ids) == {"umbrella_underlying_policy", "no_assets"}


def test_impossible_vacuous_and_redundant_rules_are_reported(raw_policy):
    policy = _with_rules(
        raw_policy,
        "prod-001",
        [
            {"id": "impossible", "when": {"attr": "age", "op": ">", "value": 120}},
        ],
    )
    policy_warn = _with_rules(
        raw_policy,
        "prod-001",
        [
            {"id": "vacuous", "when": {"attr": "risk_score", "op": "<=", "value": 100}},
            {"id": "redundant", "when": {"attr": "age", "op": "<=", "value": 90}},
        ],
    )

    impossible = {(f.kind, f.rule_ids) for f in find_conflicts(policy)}
    warnings = {(f.kind, f.rule_ids, f.severity) for f in find_conflicts(policy_warn)}

    assert ("impossible_rule", ("impossible",)) in impossible
    assert ("unreachable_product", ("impossible",)) in impossible
    assert warnings == {
        ("vacuous_rule", ("vacuous",), "warning"),
        ("redundant_rule", ("redundant",), "warning"),  # implied by age <= 80
    }


# --- Claim checking ----------------------------------------------------------------------


def test_incomplete_explanation_gets_a_counterexample(policy):
    # The agent says: "you qualify for AutoGuard because you're an adult who owns a car."
    reasons = parse_expr(
        {
            "all": [
                {"attr": "age", "op": ">=", "value": 18},
                {"attr": "owns_vehicle", "op": "==", "value": True},
            ]
        },
        policy.attributes,
    )

    check = check_claim(policy, "prod-003", reasons)

    assert not check.holds
    ce = check.counterexample
    assert ce["age"] >= 18 and ce["owns_vehicle"] is True  # satisfies the stated reasons
    assert not evaluate(policy, "prod-003", ce).eligible  # ...and is still refused
    assert check.failed_rules
    assert set(check.failed_rules) <= {"kyc_complete", "no_sanctions_hit", "auto_claims_history"}


def test_complete_explanation_is_proved(policy):
    reasons = parse_expr(
        {
            "all": [
                {"attr": "age", "op": ">=", "value": 18},
                {"attr": "kyc_verified", "op": "==", "value": True},
                {"attr": "sanctions_hit", "op": "==", "value": False},
                {"attr": "owns_vehicle", "op": "==", "value": True},
                {"attr": "claims_last_3y", "op": "<=", "value": 1},  # stricter than needed is fine
            ]
        },
        policy.attributes,
    )

    check = check_claim(policy, "prod-003", reasons)

    assert check.holds
    assert check.counterexample is None


# --- Policy diff -------------------------------------------------------------------------


def test_tightening_a_threshold_only_removes_eligibility(raw_policy, policy):
    raw = copy.deepcopy(raw_policy)
    raw["version"] = "1.1"
    raw["products"]["prod-002"]["rules"][0]["when"]["value"] = 50  # entry age 55 -> 50
    v2 = parse_policy(raw)

    diff = diff_policies(policy, v2, "prod-002")

    assert diff.changed
    assert diff.newly_eligible is None
    assert 51 <= diff.newly_ineligible["age"] <= 55
    assert evaluate(policy, "prod-002", diff.newly_ineligible).eligible
    assert not evaluate(v2, "prod-002", diff.newly_ineligible).eligible


def test_refactoring_rules_without_changing_meaning_is_proved_equivalent(raw_policy, policy):
    # Rewrite "residency in [domestic, eu]" as "residency != non_eu": same set of customers.
    raw = copy.deepcopy(raw_policy)
    raw["version"] = "1.0.1"
    raw["products"]["prod-004"]["rules"][2]["when"] = {
        "not": {"attr": "residency", "op": "==", "value": "non_eu"}
    }

    diff = diff_policies(policy, parse_policy(raw), "prod-004")

    assert not diff.changed


def test_diff_refuses_different_schemas(raw_policy, policy):
    raw = copy.deepcopy(raw_policy)
    raw["attributes"]["age"]["max"] = 110

    with pytest.raises(PolicyError, match="different customer schemas"):
        diff_policies(policy, parse_policy(raw), "prod-001")


def test_compare_ops_cover_every_allowed_operator(policy):
    # Guards the evaluator's operator table against drift from the parser's.
    c = customer(age=30, segment="retail")
    cases = {
        ("age", "==", 30): True,
        ("age", "!=", 30): False,
        ("age", "<", 30): False,
        ("age", "<=", 30): True,
        ("age", ">", 29): True,
        ("age", ">=", 31): False,
        ("age", "in", (29, 30)): True,
        ("age", "not_in", (29, 30)): False,
        ("segment", "in", ("retail",)): True,
        ("segment", "not_in", ("retail",)): False,
    }
    for (attr, op, value), expected in cases.items():
        verdict = verify_decision(
            _single_rule_policy(policy, Compare(attr, op, value)), "p", c, claimed_eligible=True
        )
        assert verdict.actual_eligible is expected, (attr, op, value)


def _single_rule_policy(policy, expr):
    from aegis.verify.policy import Policy, Product, Rule

    return Policy(
        name="ops",
        version="0",
        attributes=policy.attributes,
        global_rules=(),
        products={"p": Product("p", "p", (Rule("r", "", expr),))},
    )
