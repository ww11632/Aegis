"""The verification eval suite as a regression gate.

The hand-labelled decision, claim, and policy cases encode what the business rules are
meant to say. If a policy edit makes the engine disagree with them, the build should fail,
not just a number in a report move. The reply check has known limits, recorded as eval
failures on purpose, so only its floor is pinned here.
"""

from evaluation.run import run_verification


def test_policy_engine_matches_every_hand_labelled_case():
    result = run_verification()

    m = result.metrics
    assert m["decision_recall"] == m["decision_precision"] == 1.0
    assert m["blocking_reason_accuracy"] == 1.0
    assert m["claim_accuracy"] == m["policy_change_accuracy"] == m["policy_diff_accuracy"] == 1.0
    # Known limits only: declining or contrastive mentions, paraphrases, partial names.
    assert {f["id"] for f in result.failures} == {"rep-09", "rep-10", "rep-11", "rep-12"}
