"""Versioned eligibility policies, written as data rather than code.

A policy pack declares a typed customer schema and, per product, the rules a customer must
satisfy. Rules are a small structured language (comparisons combined with all / any / not)
instead of free-form Python, for one reason: the same rule has to mean the same thing to two
engines. The evaluator runs it on one customer; the Z3 backend reasons about every customer
the schema allows. A string of Python could only ever be run, never reasoned about.

    attributes:
      age: {type: int, min: 0, max: 120}
      segment: {type: enum, values: [retail, premium, private]}
    products:
      prod-007:
        rules:
          - id: underlying_policy
            when: {any: [{attr: owns_home, op: "==", value: true},
                         {attr: owns_vehicle, op: "==", value: true}]}

Everything is validated on load: unknown attributes, operators that do not fit the type,
and enum values outside the declared set are errors, not silently false conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

AttrType = Literal["int", "bool", "enum"]

ORDER_OPS = frozenset({"<", "<=", ">", ">="})
EQUALITY_OPS = frozenset({"==", "!="})
MEMBERSHIP_OPS = frozenset({"in", "not_in"})
ALLOWED_OPS: dict[str, frozenset[str]] = {
    "int": ORDER_OPS | EQUALITY_OPS | MEMBERSHIP_OPS,
    "bool": EQUALITY_OPS,
    "enum": EQUALITY_OPS | MEMBERSHIP_OPS,
}


class PolicyError(ValueError):
    """A policy pack, rule, or customer record that does not fit the declared schema."""


@dataclass(frozen=True)
class Attribute:
    name: str
    type: AttrType
    min: int | None = None
    max: int | None = None
    values: tuple[str, ...] = ()
    description: str = ""

    def check_value(self, value: Any, where: str) -> None:
        if self.type == "bool":
            if not isinstance(value, bool):
                raise PolicyError(f"{where}: {self.name} expects a bool, got {value!r}")
        elif self.type == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise PolicyError(f"{where}: {self.name} expects an int, got {value!r}")
            if self.min is not None and value < self.min:
                raise PolicyError(f"{where}: {self.name}={value} is below min {self.min}")
            if self.max is not None and value > self.max:
                raise PolicyError(f"{where}: {self.name}={value} is above max {self.max}")
        elif value not in self.values:
            raise PolicyError(f"{where}: {self.name}={value!r} is not one of {list(self.values)}")


# --- Rule expressions --------------------------------------------------------------------


@dataclass(frozen=True)
class Compare:
    attr: str
    op: str
    value: Any  # scalar, or a tuple for in / not_in


@dataclass(frozen=True)
class AllOf:
    items: tuple[Expr, ...]


@dataclass(frozen=True)
class AnyOf:
    items: tuple[Expr, ...]


@dataclass(frozen=True)
class Not:
    item: Expr


Expr = Compare | AllOf | AnyOf | Not


def parse_expr(raw: Any, attributes: dict[str, Attribute], where: str = "expr") -> Expr:
    """Parse and type-check one rule expression against the attribute schema."""
    if not isinstance(raw, dict) or not raw:
        raise PolicyError(f"{where}: expected a mapping, got {raw!r}")

    if "all" in raw or "any" in raw:
        key = "all" if "all" in raw else "any"
        items = raw[key]
        if len(raw) != 1 or not isinstance(items, list) or not items:
            raise PolicyError(f"{where}: '{key}' takes a non-empty list and nothing else")
        parsed = tuple(
            parse_expr(item, attributes, f"{where}.{key}[{i}]") for i, item in enumerate(items)
        )
        return AllOf(parsed) if key == "all" else AnyOf(parsed)

    if "not" in raw:
        if len(raw) != 1:
            raise PolicyError(f"{where}: 'not' takes one expression and nothing else")
        return Not(parse_expr(raw["not"], attributes, f"{where}.not"))

    if set(raw) != {"attr", "op", "value"}:
        raise PolicyError(f"{where}: a comparison needs exactly attr, op, value; got {sorted(raw)}")

    name, op, value = raw["attr"], raw["op"], raw["value"]
    attribute = attributes.get(name)
    if attribute is None:
        raise PolicyError(f"{where}: unknown attribute {name!r}")
    if op not in ALLOWED_OPS[attribute.type]:
        raise PolicyError(f"{where}: operator {op!r} does not apply to {attribute.type} {name!r}")

    if op in MEMBERSHIP_OPS:
        if not isinstance(value, list) or not value:
            raise PolicyError(f"{where}: {op!r} needs a non-empty list")
        for item in value:
            _check_literal(attribute, item, where)
        value = tuple(value)
    else:
        _check_literal(attribute, value, where)
    return Compare(name, op, value)


def _check_literal(attribute: Attribute, value: Any, where: str) -> None:
    # Literals are type-checked but not range-checked: "age <= 200" is legal, merely vacuous,
    # and reporting that is the analyser's job, not the parser's.
    if attribute.type == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise PolicyError(f"{where}: {attribute.name} compares with ints, got {value!r}")
    else:
        attribute.check_value(value, where)


def expr_to_dict(expr: Expr) -> dict:
    """Inverse of parse_expr, for traces and API responses."""
    if isinstance(expr, Compare):
        value = list(expr.value) if isinstance(expr.value, tuple) else expr.value
        return {"attr": expr.attr, "op": expr.op, "value": value}
    if isinstance(expr, AllOf):
        return {"all": [expr_to_dict(i) for i in expr.items]}
    if isinstance(expr, AnyOf):
        return {"any": [expr_to_dict(i) for i in expr.items]}
    return {"not": expr_to_dict(expr.item)}


# --- Policy pack -------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    id: str
    description: str
    when: Expr


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    rules: tuple[Rule, ...]


@dataclass(frozen=True)
class Policy:
    name: str
    version: str
    attributes: dict[str, Attribute]
    global_rules: tuple[Rule, ...]
    products: dict[str, Product] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.name}@{self.version}"

    def product(self, product_id: str) -> Product:
        try:
            return self.products[product_id]
        except KeyError:
            raise PolicyError(f"policy {self.label} has no product {product_id!r}") from None

    def rules_for(self, product_id: str) -> tuple[Rule, ...]:
        """Global rules first, then the product's own: the full eligibility condition."""
        return self.global_rules + self.product(product_id).rules

    def validate_customer(self, customer: dict[str, Any]) -> None:
        missing = sorted(set(self.attributes) - set(customer))
        if missing:
            raise PolicyError(f"customer is missing attributes: {missing}")
        for name, attribute in self.attributes.items():
            attribute.check_value(customer[name], "customer")


def parse_policy(raw: dict) -> Policy:
    for key in ("name", "version", "attributes", "products"):
        if key not in raw:
            raise PolicyError(f"policy is missing '{key}'")

    attributes: dict[str, Attribute] = {}
    for name, spec in raw["attributes"].items():
        attributes[name] = _parse_attribute(name, spec)

    global_rules = _parse_rules(raw.get("global_rules", []), attributes, "global_rules")
    seen = {r.id for r in global_rules}

    products: dict[str, Product] = {}
    for product_id, spec in raw["products"].items():
        rules = _parse_rules(spec.get("rules", []), attributes, product_id)
        clash = seen & {r.id for r in rules}
        if clash:
            raise PolicyError(f"{product_id}: rule ids shadow global rules: {sorted(clash)}")
        products[product_id] = Product(product_id, spec.get("name", product_id), rules)

    return Policy(
        name=str(raw["name"]),
        version=str(raw["version"]),
        attributes=attributes,
        global_rules=global_rules,
        products=products,
    )


def load_policy(path: str | Path) -> Policy:
    with open(path, encoding="utf-8") as f:
        return parse_policy(yaml.safe_load(f))


def _parse_attribute(name: str, spec: dict) -> Attribute:
    kind = spec.get("type")
    if kind == "int":
        lo, hi = spec.get("min"), spec.get("max")
        if lo is None or hi is None or lo > hi:
            raise PolicyError(f"attribute {name}: int needs min <= max")
        return Attribute(name, "int", min=lo, max=hi, description=spec.get("description", ""))
    if kind == "bool":
        return Attribute(name, "bool", description=spec.get("description", ""))
    if kind == "enum":
        values = spec.get("values") or []
        if not values or len(set(values)) != len(values):
            raise PolicyError(f"attribute {name}: enum needs distinct values")
        return Attribute(
            name, "enum", values=tuple(values), description=spec.get("description", "")
        )
    raise PolicyError(f"attribute {name}: unknown type {kind!r}")


def _parse_rules(raw: list, attributes: dict[str, Attribute], where: str) -> tuple[Rule, ...]:
    rules: list[Rule] = []
    ids: set[str] = set()
    for i, spec in enumerate(raw):
        rule_id = spec.get("id")
        if not rule_id:
            raise PolicyError(f"{where}[{i}]: rule needs an id")
        if rule_id in ids:
            raise PolicyError(f"{where}: duplicate rule id {rule_id!r}")
        ids.add(rule_id)
        when = parse_expr(spec.get("when"), attributes, f"{where}.{rule_id}")
        rules.append(Rule(rule_id, spec.get("description", ""), when))
    return tuple(rules)
