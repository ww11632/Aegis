"""The eligibility gate between what the catalog returns and what the agent may recommend.

The catalog answers "which products match what the customer asked for". It knows nothing
about who the customer is. The gate answers the other half: of those candidates, which can
this customer actually have under the current policy. Only those reach the answer prompt
as recommendable, and the finished reply is checked again afterwards (`names_in_reply`),
because a prompt is an instruction, not a guarantee.

The gate fails closed: a product the policy does not cover is never treated as eligible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from aegis.verify.policy import Policy
from aegis.verify.solver import DecisionCheck, verify_decision


@dataclass(frozen=True)
class Blocked:
    product: dict
    check: DecisionCheck

    @property
    def reasons(self) -> list[str]:
        return self.check.verdict.failed


@dataclass
class Screening:
    policy: str
    eligible: list[dict] = field(default_factory=list)
    blocked: list[Blocked] = field(default_factory=list)
    unverified: list[dict] = field(default_factory=list)  # not covered by the policy

    @property
    def excluded(self) -> list[dict]:
        return [b.product for b in self.blocked] + self.unverified

    def summary(self) -> str:
        """One trace line. Rule ids only: customer values never enter the trace."""
        parts = [f"policy {self.policy}"]
        parts.append("eligible: " + (", ".join(p["id"] for p in self.eligible) or "none"))
        if self.blocked:
            parts.append(
                "blocked: "
                + ", ".join(f"{b.product['id']} ({', '.join(b.reasons)})" for b in self.blocked)
            )
        if self.unverified:
            parts.append(
                "not in policy, excluded: " + ", ".join(p["id"] for p in self.unverified)
            )
        return " — ".join(parts)


def screen_products(policy: Policy, customer: dict[str, Any], products: list[dict]) -> Screening:
    """Partition catalog candidates by eligibility, each checked by evaluator and Z3.

    Raises PolicyError if the customer record does not fit the policy's schema.
    """
    policy.validate_customer(customer)
    screening = Screening(policy=policy.label)
    seen: set[str] = set()
    for product in products:
        product_id = product.get("id")
        if not product_id or product_id in seen:
            continue
        seen.add(product_id)
        if product_id not in policy.products:
            screening.unverified.append(product)
            continue
        # The candidate is the agent's implicit claim: "this one could suit the customer".
        check = verify_decision(policy, product_id, customer, claimed_eligible=True)
        if check.actual_eligible:
            screening.eligible.append(product)
        else:
            screening.blocked.append(Blocked(product, check))
    return screening


def names_in_reply(reply: str, products: list[dict]) -> list[str]:
    """Ids of the given products that the reply mentions, by id or by name."""
    text = reply.casefold()
    hits = []
    for product in products:
        labels = [product.get("id", ""), product.get("name", "")]
        if any(label and label.casefold() in text for label in labels):
            hits.append(product["id"])
    return hits
