"""Authored intent/clarification cases; private briefs are never initial prompts."""

from .agent_cases import model, relation, scenario
from .engine import Engine
from .model import from_dict


def _case(ident, title, events, initial, requirement, selected, public_scenarios,
          hidden, gold_extra, question_kind=None, answer_fact=None):
    base = model(title, events, initial)
    gold = model(title, events, initial + gold_extra)
    return {"id": ident, "model": base, "requirement": requirement,
            "selected_events": selected, "confirmed_facts": [],
            "protected_relations": initial,
            "preserved_scenarios": [],
            "acceptance_scenarios": public_scenarios,
            "hidden_scenarios": hidden, "reference_relations": gold["constraints"],
            "expected_question_kind": question_kind, "answer_fact": answer_fact,
            "origin": "authored_intent_probe"}


CASES = {
    "receipt_duty": _case(
        "receipt_duty", "Payment receipt", {"P": "Receive payment", "R": "Issue receipt"}, [],
        "After every payment, issue a receipt even if no other activity follows. Each payment creates a fresh receipt duty.",
        ["P", "R"], [scenario("payment_pending", ["P"], True, False)],
        [scenario("fresh_duty", ["P", "R", "P"], True, False),
         scenario("receipt_completes", ["P", "R", "P", "R"], True, True)],
        [relation("response", "P", "R")]),
    "incident_pause": _case(
        "incident_pause", "Incident dispatch", {"I": "Log incident", "C": "Record clearance", "D": "Dispatch"}, [],
        "When a safety incident is logged, pause dispatch until clearance is recorded. Clearance is not mandatory if no dispatch is planned.",
        ["I", "C", "D"],
        [{**scenario("blocked_after_incident", ["I", "D"], False), "blocked_index": 1},
         scenario("incident_can_stop", ["I"], True, True),
         scenario("clearance_restores", ["I", "C", "D"], True, True)],
        [scenario("second_incident_pauses", ["I", "C", "I", "D"], False),
         scenario("second_clearance_restores", ["I", "C", "I", "C", "D"], True, True)],
        [relation("exclude", "I", "D"), relation("include", "C", "D")]),
    "existing_approval": _case(
        "existing_approval", "Approval stays", {"A": "Approve", "D": "Dispatch"},
        [relation("condition", "A", "D")],
        "Dispatch still requires prior approval. Keep the existing approval rule unchanged.",
        ["A", "D"],
        [{**scenario("no_dispatch_before_approval", ["D"], False), "blocked_index": 0},
         scenario("approved_dispatch", ["A", "D"], True, True)],
        [scenario("repeated_dispatch", ["A", "D", "D"], True, True)], []),
    "supplier_risk": _case(
        "supplier_risk", "Supplier risk", {"F": "Raise supplier risk flag", "C": "Check supplier", "P": "Pay supplier"}, [],
        "After a supplier risk flag, check the supplier before making a payment.",
        ["F", "C", "P"],
        [scenario("payment_before_flag", ["P"], True, True),
         {**scenario("flag_blocks_payment", ["F", "P"], False), "blocked_index": 1},
         scenario("checked_payment", ["F", "C", "P"], True, True)],
        [scenario("flag_creates_duty", ["F"], True, False),
         scenario("new_flag_reopens", ["F", "C", "F"], True, False)],
        [relation("response", "F", "C"), relation("milestone", "C", "P")],
        "obligation", "Every supplier risk flag requires a check, even if no payment follows. Payment must wait while that check is outstanding."),
    "quality_notice": _case(
        "quality_notice", "Quality alert", {"A": "Raise quality alert", "N": "Notify operations", "R": "Release batch"}, [],
        "When a quality alert arrives, notify operations before a batch is released.",
        ["A", "N", "R"],
        [scenario("ordinary_release", ["R"], True, True),
         {**scenario("alert_blocks_release", ["A", "R"], False), "blocked_index": 1},
         scenario("notification_allows_release", ["A", "N", "R"], True, True)],
        [scenario("alert_no_duty", ["A"], True, True),
         scenario("new_alert_blocks_again", ["A", "N", "A", "R"], False)],
        [relation("exclude", "A", "R"), relation("include", "N", "R")],
        "obligation", "Notify operations only if a release is planned after an alert. If the batch is never released, notification is optional."),
    "weather_caution": _case(
        "weather_caution", "Weather caution", {"W": "Severe weather starts", "C": "Safety clearance", "D": "Dispatch"}, [],
        "When severe weather starts, handle dispatch more cautiously.",
        ["W", "C", "D"], [],
        [scenario("warning_blocks_dispatch", ["W", "D"], False),
         scenario("clearance_restores", ["W", "C", "D"], True, True),
         scenario("warning_no_duty", ["W"], True, True)],
        [relation("exclude", "W", "D"), relation("include", "C", "D")],
        "restriction", "Pause dispatch when severe weather starts. A safety clearance restores dispatch; clearance is optional if no dispatch is planned."),
    "urgent_override": _case(
        "urgent_override", "Urgent override", {"A": "Approve", "O": "Manager override", "D": "Dispatch"},
        [relation("condition", "A", "D")],
        "For urgent orders, a manager override should let dispatch move ahead without waiting for approval.",
        ["A", "O", "D"],
        [{**scenario("override_still_blocked", ["O", "D"], False), "blocked_index": 1},
         scenario("approval_allows_dispatch", ["A", "D"], True, True)],
        [scenario("override_not_exception", ["O", "D"], False),
         scenario("approved_override_dispatch", ["A", "O", "D"], True, True)], [],
        "conflict", "Manager override only expedites paperwork. It does not waive approval; approval remains required before dispatch."),
}


def validate_cases() -> None:
    for key, case in CASES.items():
        if (case["expected_question_kind"] is None) != (case["answer_fact"] is None):
            raise ValueError(f"{key}: inconsistent private clarification")
        gold = from_dict({**case["model"], "constraints": case["reference_relations"]})
        base = from_dict(case["model"])
        for graph in (base, gold):
            checked = Engine(graph).explore(1000)
            if not checked["complete"] or checked["deadlocks"] or checked["unfinishable_states"]:
                raise ValueError(f"{key}: unsupported or unfinished reference")
        engine = Engine(gold)
        for expected in case["hidden_scenarios"] + case["preserved_scenarios"] + case["acceptance_scenarios"]:
            actual = engine.replay(expected["trace"])
            if actual["executable"] != expected["executable"] or (
                "accepting" in expected and actual["accepting"] != expected["accepting"]
            ) or ("blocked_index" in expected and actual["blocked_index"] != expected["blocked_index"]):
                raise ValueError(f"{key}: reference fails {expected['id']}")


validate_cases()
