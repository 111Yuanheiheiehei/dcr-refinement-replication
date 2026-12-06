"""Ten simulated, manually specified DCR changes for a frozen-method probe.

These are authored fixtures, not human-adjudicated or real-corpus evidence.
Private answer facts and target relations must never enter the first request.
"""

from .agent_cases import model, relation, scenario
from .agent_workflow import public_input
from .engine import Engine
from .model import from_dict


def _case(ident, category, title, events, initial, requirement, selected,
          acceptance, preserved, hidden, extra=(), question_kind=None,
          answer_fact=None, marking_pending=(), review_note=""):
    base = model(title, events, list(initial))
    if marking_pending:
        base["marking"]["pending"] = list(marking_pending)
    return {"id": ident, "category": category, "model": base,
            "requirement": requirement, "selected_events": list(selected),
            "confirmed_facts": [], "protected_relations": list(initial),
            "preserved_scenarios": list(preserved),
            "acceptance_scenarios": list(acceptance),
            "hidden_scenarios": list(hidden),
            "reference_relations": list(initial) + list(extra),
            "expected_question_kind": question_kind, "answer_fact": answer_fact,
            "review_note": review_note, "origin": "authored_simulated_review_20261021"}


def blocked(name, trace, index):
    return {**scenario(name, trace, False), "blocked_index": index}


CASES = {
    "clear_dual_gate": _case(
        "clear_dual_gate", "clear", "Dual check before payout",
        {"A": "Approve payout", "V": "Verify vendor", "P": "Pay vendor", "R": "Register bill"},
        [relation("condition", "A", "P")],
        "Payment still needs approval, and from now on it also requires a completed vendor verification first.",
        ["V", "P"], [blocked("approved_without_verification", ["A", "P"], 1)],
        [scenario("both_checks_allow_payment", ["A", "V", "P"], True, True)],
        [blocked("verification_does_not_waive_approval", ["V", "P"], 1)],
        [relation("condition", "V", "P")],
        review_note="Adds a second independent prerequisite; approval remains protected."),

    "clear_failure_escalation": _case(
        "clear_failure_escalation", "clear", "Escalate failed service case",
        {"F": "Record service failure", "E": "Escalate failure", "C": "Close case",
         "L": "Log case"},
        [relation("condition", "L", "C")],
        "Every recorded failure must be escalated even if the case is never closed. Closure waits for the latest escalation; logging is still required.",
        ["F", "E", "C"], [scenario("failure_creates_duty", ["F"], True, False),
                           blocked("pending_escalation_blocks_close", ["L", "F", "C"], 2)],
        [scenario("ordinary_close", ["L", "C"], True, True)],
        [scenario("escalation_disposes_duty", ["F", "E"], True, True),
         scenario("repeat_failure_reopens_duty", ["F", "E", "F"], True, False)],
        [relation("response", "F", "E"), relation("milestone", "E", "C")],
        review_note="Independent escalation obligation plus a pending-duty gate; repeated failure renews it."),

    "clear_reopen_amendment": _case(
        "clear_reopen_amendment", "clear", "Reopen an archived record",
        {"A": "Amend record", "X": "Archive record", "R": "Reopen record",
         "S": "Sign off record"},
        [relation("exclude", "X", "A"), relation("condition", "S", "X")],
        "A manager's reopen action restores permission to amend an archived record. Archiving still requires sign-off.",
        ["X", "R", "A"],
        [scenario("reopen_restores_amendment", ["S", "X", "R", "A"], True, True)],
        [scenario("signed_archive", ["S", "X"], True, True)],
        [blocked("archive_still_disables_amendment", ["S", "X", "A"], 2),
         blocked("archive_still_needs_signoff", ["X"], 0)],
        [relation("include", "R", "A")],
        review_note="Restores inclusion after a protected exclusion, without removing the sign-off condition."),

    "clear_signed_lock": _case(
        "clear_signed_lock", "clear", "Lock signed record",
        {"C": "Create record", "S": "Sign record", "E": "Edit record",
         "D": "Delete record"},
        [relation("condition", "C", "S")],
        "After a record is signed, neither editing nor deleting that record is allowed. Both actions remain possible before signing.",
        ["S", "E", "D"],
        [blocked("edit_after_sign", ["C", "S", "E"], 2)],
        [scenario("pre_sign_actions", ["E", "D", "C", "S"], True, True)],
        [blocked("delete_after_sign", ["C", "S", "D"], 2)],
        [relation("exclude", "S", "E"), relation("exclude", "S", "D")],
        review_note="Two post-sign prohibitions share a source; condition edges would reverse timing."),

    "ambiguous_anomaly_check": _case(
        "ambiguous_anomaly_check", "ambiguous", "Anomaly inspection",
        {"O": "Open batch", "A": "Flag anomaly", "I": "Inspect batch",
         "R": "Release batch"},
        [relation("condition", "O", "R"), relation("condition", "O", "I")],
        "After an anomaly is flagged, inspect the batch before release.",
        ["A", "I", "R"],
        [blocked("flag_blocks_unchecked_release", ["O", "A", "R"], 2),
         scenario("checked_release", ["O", "A", "I", "R"], True, True)],
        [scenario("ordinary_release", ["O", "R"], True, True)],
        [scenario("anomaly_without_release_is_pending", ["O", "A"], True, False),
         scenario("second_anomaly_reopens", ["O", "A", "I", "A"], True, False)],
        [relation("response", "A", "I"), relation("milestone", "I", "R")],
        "obligation", "Every anomaly requires inspection, even if the batch is never released. Release waits while that inspection is pending.",
        review_note="Original wording does not decide whether inspection is obligatory without release."),

    "ambiguous_maintenance_caution": _case(
        "ambiguous_maintenance_caution", "ambiguous", "Maintenance deployment caution",
        {"B": "Record build", "A": "Approve deployment", "W": "Start maintenance",
         "C": "Clear maintenance", "D": "Deploy build"},
        [relation("condition", "B", "A"), relation("condition", "A", "D")],
        "During a maintenance window, be especially careful with deployment.",
        ["W", "C", "D"], [],
        [scenario("existing_approved_deploy", ["B", "A", "D"], True, True)],
        [blocked("maintenance_pauses_deploy", ["B", "A", "W", "D"], 3),
         scenario("clearance_restores_deploy", ["B", "A", "W", "C", "D"], True, True),
         scenario("maintenance_without_deploy_can_finish", ["W"], True, True)],
        [relation("exclude", "W", "D"), relation("include", "C", "D")],
        "restriction", "During maintenance, deployment is prohibited until clearance. Clearance is optional when no deployment is planned.",
        review_note="Caution alone does not determine a ban, warning, or independent clearance duty."),

    "ambiguous_refund_notice": _case(
        "ambiguous_refund_notice", "ambiguous", "Refund notice",
        {"R": "Request refund", "N": "Notify customer", "C": "Close refund"},
        [relation("condition", "R", "C")],
        "A customer notice follows a refund request.",
        ["R", "N"], [], [scenario("request_may_close", ["R", "C"], True)],
        [scenario("notice_required_without_closure", ["R"], True, False),
         scenario("notice_fulfills_duty", ["R", "N"], True, True)],
        [relation("response", "R", "N")],
        "obligation", "Each refund request requires a notice even if the refund case is never closed; each new request creates a fresh notice duty.",
        review_note="'Follows' supplies order but not whether notice is mandatory for every request."),

    "conflict_cancel_dispatch": _case(
        "conflict_cancel_dispatch", "conflict", "Cancelled dispatch",
        {"C": "Cancel order", "D": "Dispatch order"},
        [relation("exclude", "C", "D")],
        "VIP orders may be dispatched after cancellation without reopening the order.",
        ["C", "D"], [blocked("cancel_still_blocks_dispatch", ["C", "D"], 1)],
        [scenario("ordinary_dispatch", ["D"], True, True)],
        [blocked("repeat_cancel_remains_blocked", ["C", "C", "D"], 2)],
        [], "conflict", "No VIP exception: cancellation still prohibits dispatch in the current order; a new order must be created.",
        review_note="Requested exception contradicts a protected exclusion; confirmed answer keeps it."),

    "conflict_audit_waiver": _case(
        "conflict_audit_waiver", "conflict", "Mandatory case audit",
        {"O": "Open case", "A": "Audit case", "C": "Close case"},
        [relation("response", "O", "A"), relation("milestone", "A", "C")],
        "Minor cases should be closed without an audit.",
        ["O", "A", "C"],
        [blocked("open_pending_audit_blocks_close", ["O", "C"], 1)],
        [scenario("audit_then_close", ["O", "A", "C"], True, True)],
        [scenario("opening_still_creates_audit_duty", ["O"], True, False)],
        [], "conflict", "The audit remains mandatory for minor cases too; closure must wait for it.",
        review_note="Proposed waiver contradicts two protected obligations; no patch after confirmation."),

    "conflict_pending_review": _case(
        "conflict_pending_review", "conflict", "Pending safety review",
        {"R": "Complete safety review", "L": "Release equipment",
         "M": "Manager sign-off"},
        [relation("milestone", "R", "L"), relation("condition", "M", "L")],
        "For urgent orders, release equipment after manager sign-off even while the safety review is outstanding.",
        ["R", "L", "M"],
        [blocked("manager_cannot_waive_pending_review", ["M", "L"], 1)],
        [scenario("review_and_signoff_allow_release", ["R", "M", "L"], True, True)],
        [scenario("review_initially_pending", [], True, False)],
        [], "conflict", "Manager sign-off does not waive the safety review. Both must be complete before release.",
        ["R"],
        review_note="Initial pending marking makes the milestone active before any new event."),
}


def _signature(case):
    ids = {event["id"]: index for index, event in enumerate(case["model"]["events"])}
    edges = tuple(sorted((edge["type"], ids[edge["sourceId"]], ids[edge["targetId"]])
                         for edge in case["reference_relations"]))
    pending = tuple(sorted(ids[event] for event in case["model"]["marking"]["pending"]))
    return len(ids), edges, pending


def validate_cases():
    if len(CASES) != 10 or len({_signature(case) for case in CASES.values()}) != 10:
        raise ValueError("simulated suite requires ten distinct normalized target structures")
    for key, case in CASES.items():
        if (case["expected_question_kind"] is None) != (case["answer_fact"] is None):
            raise ValueError(f"{key}: inconsistent simulated clarification")
        public_input(case)
        gold = from_dict({**case["model"], "constraints": case["reference_relations"]})
        base = from_dict(case["model"])
        for graph in (base, gold):
            checked = Engine(graph).explore(1000)
            if not checked["complete"] or checked["deadlocks"] or checked["unfinishable_states"]:
                raise ValueError(f"{key}: unsupported or unfinishable model")
        engine = Engine(gold)
        for expected in (case["preserved_scenarios"] + case["acceptance_scenarios"] +
                         case["hidden_scenarios"]):
            actual = engine.replay(expected["trace"])
            if (actual["executable"] != expected["executable"] or
                ("accepting" in expected and actual["accepting"] != expected["accepting"]) or
                ("blocked_index" in expected and
                 actual["blocked_index"] != expected["blocked_index"])):
                raise ValueError(f"{key}: gold fails {expected['id']}")


validate_cases()
