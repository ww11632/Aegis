"""The eligibility gate inside the recommendation agent.

The catalog finds products that match the request; the gate removes the ones this customer
cannot have, and checks the finished reply for any that slipped through anyway.
"""

from pathlib import Path

import pytest

from aegis.agents.recommendation import NONE_ELIGIBLE_REPLY, RecommendationAgent
from aegis.harness.context import AgentContext
from aegis.verify import load_policy
from aegis.verify.gate import names_in_reply, screen_products
from tests.test_agents import RecordingLLM, StubCatalog

POLICY = load_policy(Path(__file__).resolve().parent.parent / "data/policies/insurance-v1.yaml")

TRAVEL_PLUS = {"id": "prod-001", "name": "SafeTravel Plus", "monthly_premium": 45,
               "coverage_limit": 500000}
TERM_LIFE = {"id": "prod-002", "name": "FamilyShield Term 20", "monthly_premium": 35,
             "coverage_limit": 1000000}
TRAVEL_BASIC = {"id": "prod-008", "name": "SafeTravel Basic", "monthly_premium": 15,
                "coverage_limit": 100000}
NOT_IN_POLICY = {"id": "prod-999", "name": "PetCare Mystery", "monthly_premium": 9}


def customer(**overrides) -> dict:
    base = {
        "age": 60, "annual_income": 50_000, "claims_last_3y": 0, "risk_score": 30,
        "owns_home": False, "owns_vehicle": False, "kyc_verified": True,
        "sanctions_hit": False, "segment": "retail", "residency": "domestic",
    }
    return base | overrides


class ScriptedReplyLLM(RecordingLLM):
    """Plans one search then answers, and writes whatever reply the test scripts."""

    def __init__(self, reply: str):
        super().__init__()
        self.reply = reply

    async def generate(self, prompt, *, system="", temperature=0.3):
        await super().generate(prompt, system=system, temperature=temperature)
        return self.reply


def actions(result) -> list[str]:
    return [s.action for s in result.trace]


# --- screen_products ---------------------------------------------------------------------


def test_screening_partitions_candidates_and_fails_closed():
    screening = screen_products(
        POLICY, customer(), [TRAVEL_PLUS, TERM_LIFE, TRAVEL_PLUS, NOT_IN_POLICY]
    )

    assert [p["id"] for p in screening.eligible] == ["prod-001"]  # deduplicated
    assert [(b.product["id"], b.reasons) for b in screening.blocked] == [
        ("prod-002", ["term_max_entry_age"]),
    ]
    assert [p["id"] for p in screening.unverified] == ["prod-999"]  # no rules, no offer


def test_screening_summary_carries_rule_ids_but_never_customer_values():
    summary = screen_products(POLICY, customer(annual_income=54_321), [TERM_LIFE]).summary()

    assert "term_max_entry_age" in summary
    assert "54321" not in summary and "60" not in summary


def test_reply_scan_matches_names_and_ids_case_insensitively():
    reply = "I'd suggest SAFETRAVEL PLUS, or prod-002 if you prefer."

    assert names_in_reply(reply, [TRAVEL_PLUS, TERM_LIFE, TRAVEL_BASIC]) == [
        "prod-001", "prod-002",
    ]


# --- inside the agent --------------------------------------------------------------------


async def test_blocked_products_are_withheld_from_the_answer_prompt():
    llm = ScriptedReplyLLM("SafeTravel Plus at $45/month fits a trip abroad.")
    catalog = StubCatalog([TRAVEL_PLUS, TERM_LIFE])
    agent = RecommendationAgent(llm, catalog=catalog, policy=POLICY)

    result = await agent.run("cover for my trip", ctx=AgentContext(customer=customer()))

    assert actions(result) == [
        "plan_step", "mcp_tool_result", "plan_step",
        "verify_eligibility", "llm_answer", "verify_reply",
    ]
    gate = result.trace[3].detail
    assert "eligible: prod-001" in gate and "prod-002 (term_max_entry_age)" in gate
    answer_prompt = llm.prompts[-1]
    assert "You may recommend only: SafeTravel Plus (prod-001)" in answer_prompt
    assert "do not recommend or name: FamilyShield Term 20 (prod-002)" in answer_prompt
    assert result.trace[-1].detail.startswith("confirmed")
    assert result.reply == "SafeTravel Plus at $45/month fits a trip abroad."


async def test_a_reply_that_names_a_blocked_product_is_replaced():
    # The model ignores the instruction and recommends term life to a 60-year-old.
    llm = ScriptedReplyLLM("FamilyShield Term 20 is perfect for you.")
    agent = RecommendationAgent(llm, catalog=StubCatalog([TRAVEL_PLUS, TERM_LIFE]), policy=POLICY)

    result = await agent.run("what should I buy", ctx=AgentContext(customer=customer()))

    assert "refuted" in result.trace[-1].detail and "prod-002" in result.trace[-1].detail
    assert "FamilyShield" not in result.reply
    assert "SafeTravel Plus ($45/month, coverage up to $500,000)" in result.reply
    assert "subject to underwriting" in result.reply


async def test_when_nothing_is_eligible_the_agent_abstains_without_a_model_answer():
    llm = ScriptedReplyLLM("should never be used")
    agent = RecommendationAgent(llm, catalog=StubCatalog([TRAVEL_PLUS, TERM_LIFE]), policy=POLICY)

    result = await agent.run(
        "cover for my trip", ctx=AgentContext(customer=customer(kyc_verified=False))
    )

    assert result.reply == NONE_ELIGIBLE_REPLY
    assert actions(result)[-2:] == ["verify_eligibility", "abstain"]
    assert "llm_answer" not in actions(result)


async def test_without_a_profile_the_gate_says_it_did_not_run():
    llm = ScriptedReplyLLM("FamilyShield Term 20 is a good fit.")
    agent = RecommendationAgent(llm, catalog=StubCatalog([TERM_LIFE]), policy=POLICY)

    result = await agent.run("what should I buy", ctx=AgentContext())

    assert "verify_skipped" in actions(result)
    assert "verify_reply" not in actions(result)
    assert "Eligibility check" not in llm.prompts[-1]


async def test_without_a_policy_the_agent_behaves_as_before():
    agent = RecommendationAgent(ScriptedReplyLLM("x"), catalog=StubCatalog([TERM_LIFE]))

    result = await agent.run("what should I buy", ctx=AgentContext(customer=customer()))

    assert not any(a.startswith("verify") for a in actions(result))


@pytest.mark.parametrize("bad", [{"age": 30}, customer(age=-1), customer(segment="vip")])
async def test_an_invalid_profile_skips_the_gate_and_says_why(bad):
    agent = RecommendationAgent(ScriptedReplyLLM("x"), catalog=StubCatalog([TERM_LIFE]),
                                policy=POLICY)

    result = await agent.run("what should I buy", ctx=AgentContext(customer=bad))

    [skipped] = [s for s in result.trace if s.action == "verify_skipped"]
    assert skipped.detail.startswith("invalid profile")
