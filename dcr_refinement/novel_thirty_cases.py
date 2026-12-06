"""Thirty newly authored, synthetic DCR change fixtures for a frozen test run.

These are not real-corpus samples or independently human adjudicated. Target
graphs and simulated answers are private evaluation data, never prompt inputs.
"""

from .agent_cases import model, relation, scenario
from .agent_workflow import public_input
from .clarification import difference
from .engine import Engine
from .model import from_dict


def r(kind, source, target):
    return relation(kind, source, target)


SPECS = [
    # id, category, title, events, initial edges, new edges, selected events,
    # public request, private answer, expected question kind, question focus
    ("c01", "clear", "Vendor payment", {"O":"Open purchase order","V":"Verify supplier","P":"Pay supplier","A":"Archive order"},
     [("condition","O","P")], [("condition","V","P")], ["V","P"],
     "Supplier payment now requires supplier verification as well as the existing purchase order.", None, None, ()),
    ("c02", "clear", "Signed contract", {"D":"Draft contract","A":"Approve contract","E":"Edit contract","F":"File contract"},
     [("condition","D","A")], [("exclude","A","E")], ["A","E"],
     "After approval, editing this contract is prohibited; editing before approval remains possible.", None, None, ()),
    ("c03", "clear", "Warehouse loading", {"M":"Make goods","W":"Raise loading alarm","C":"Clear alarm","S":"Ship goods","L":"Log shipment"},
     [("condition","M","S")], [("exclude","W","S"),("include","C","S")], ["W","C","S"],
     "A loading alarm suspends shipment until the alarm is cleared. Production is still required before shipment.", None, None, ()),
    ("c04", "clear", "Complaint receipt", {"O":"Open complaint","R":"Receive evidence","N":"Acknowledge evidence","C":"Close complaint"},
     [("condition","O","C")], [("response","R","N")], ["R","N"],
     "Every receipt of evidence requires an acknowledgement, even if the complaint is never closed.", None, None, ()),
    ("c05", "clear", "Safety incident", {"O":"Open incident","F":"Log fault","A":"Assess fault","C":"Close incident","L":"Log closure"},
     [("condition","O","C"),("condition","A","C")], [("response","F","A"),("milestone","A","C")], ["F","A","C"],
     "Each fault must be assessed even without closure; closure waits while an assessment is pending. Existing closure prerequisites remain.", None, None, ()),
    ("c06", "clear", "Archive correction", {"S":"Sign record","X":"Archive record","E":"Correct record","R":"Reopen record"},
     [("condition","S","X"),("exclude","X","E")], [("include","R","E")], ["X","R","E"],
     "Reopening an archived record restores the ability to correct it; archiving still requires signing.", None, None, ()),
    ("c07", "clear", "Incident follow-up", {"I":"Report incident","R":"Respond to incident","C":"Close incident","M":"Record metrics"},
     [("response","I","R")], [("condition","R","C")], ["R","C"],
     "An incident cannot be closed until a response has occurred. The existing response duty remains.", None, None, ()),
    ("c08", "clear", "Locked application", {"C":"Create application","S":"Sign application","E":"Edit application","D":"Delete application"},
     [("condition","C","S")], [("exclude","S","E"),("exclude","S","D")], ["S","E","D"],
     "Signing permanently disables both editing and deletion of this application; both remain possible beforehand.", None, None, ()),
    ("c09", "clear", "Invoice notice", {"O":"Open invoice","P":"Post invoice","N":"Notify client","C":"Close account"},
     [("condition","O","P")], [("response","P","N"),("milestone","N","C")], ["P","N","C"],
     "Each posted invoice requires client notification even without account closure; closure waits for any pending notification.", None, None, ()),
    ("c10", "clear", "Equipment release", {"A":"Approve release","D":"Deliver equipment","R":"Request calibration","L":"Log calibration","Q":"Check quality"},
     [("condition","A","D"),("response","R","L")], [("condition","Q","D")], ["Q","D"],
     "Delivery now requires a completed quality check in addition to release approval; calibration duties are unchanged.", None, None, ()),

    ("a01", "ambiguous", "Parcel inspection", {"O":"Open parcel","F":"Flag damage","I":"Inspect parcel","S":"Send parcel"},
     [("condition","O","S")], [("response","F","I"),("milestone","I","S")], ["F","I","S"],
     "After damage is flagged, inspect the parcel before sending it.",
     "Every damage flag requires inspection even if the parcel is never sent; sending waits for any pending inspection.", "obligation", ("inspect", "send", "even if")),
    ("a02", "ambiguous", "Return notice", {"P":"Purchase item","R":"Request return","N":"Notify warehouse","C":"Close return"},
     [("condition","P","C"),("condition","R","C")], [("response","R","N")], ["R","N"],
     "A warehouse notice follows a return request.",
     "Every return request requires a warehouse notice even if the return is never closed.", "obligation", ("notice", "return", "every")),
    ("a03", "ambiguous", "Dispatch caution", {"A":"Approve dispatch","W":"Start storm watch","C":"Clear storm watch","D":"Dispatch truck"},
     [("condition","A","D")], [("exclude","W","D"),("include","C","D")], ["W","C","D"],
     "During a storm watch, take extra care with dispatch.",
     "A storm watch prohibits dispatch until the watch is cleared; no clearance duty is created when no dispatch is planned.", "restriction", ("dispatch", "storm", "prohibit")),
    ("a04", "ambiguous", "Late claim review", {"O":"Open claim","L":"Mark late","R":"Review claim","C":"Close claim"},
     [("condition","O","C"),("condition","O","R")], [("response","L","R"),("milestone","R","C")], ["L","R","C"],
     "Review late claims before closing them.",
     "Every late claim requires review even if it is never closed; closure waits while review is pending.", "obligation", ("review", "close", "even if")),
    ("a05", "ambiguous", "Export caution", {"X":"Prepare export","F":"Flag risk","U":"Clear risk","E":"Export data"},
     [("condition","X","E"),("condition","X","U")], [("exclude","F","E"),("include","U","E")], ["F","U","E"],
     "Be careful about exports after a risk flag.",
     "A risk flag blocks export until the risk is cleared; it is not merely an advisory warning.", "restriction", ("export", "risk", "block")),
    ("a06", "ambiguous", "Build quality", {"B":"Build software","R":"Release software","Q":"Run quality check","L":"Log release"},
     [("condition","B","R")], [("response","B","Q")], ["B","Q"],
     "A quality check follows a build.",
     "Every build creates a quality-check duty even when no release is planned.", "obligation", ("quality", "build", "every")),
    ("a07", "ambiguous", "Temperature alert", {"O":"Open batch","K":"Record batch","T":"Flag temperature rise","R":"Recheck temperature","S":"Ship batch"},
     [("response","O","K")], [("response","T","R"),("milestone","R","S")], ["T","R","S"],
     "Recheck temperature after a rise before shipping.",
     "Each temperature rise creates a recheck duty even if shipping is cancelled; shipping waits while it is pending.", "obligation", ("temperature", "ship", "even if")),
    ("a08", "ambiguous", "Refund audit", {"Q":"Quote refund","F":"File refund","N":"Notify auditor","C":"Close refund"},
     [("condition","Q","F")], [("response","F","N")], ["F","N"],
     "The auditor should hear about filed refunds.",
     "Every filed refund requires an auditor notification even when the refund is not closed.", "obligation", ("auditor", "refund", "every")),
    ("a09", "ambiguous", "Clinic access", {"V":"Verify identity","A":"Access record","H":"Raise privacy hold","C":"Clear privacy hold","L":"Log access"},
     [("condition","V","A")], [("exclude","H","A"),("include","C","A")], ["H","C","A"],
     "Handle access carefully while a privacy hold is active.",
     "An active privacy hold forbids record access until cleared; the identity check still applies.", "restriction", ("access", "privacy", "forbid")),
    ("a10", "ambiguous", "Account closure", {"L":"Log account","W":"Verify account","Z":"Freeze account","N":"Notify owner","X":"Close account"},
     [("condition","L","Z"),("condition","W","Z")], [("response","Z","N"),("milestone","N","X")], ["Z","N","X"],
     "Notify the owner after freezing the account before closure.",
     "Every freeze requires owner notification even if closure never occurs; closure waits for notification.", "obligation", ("notify", "closure", "even if")),

    ("f01", "conflict", "Cancelled shipment", {"C":"Cancel shipment","D":"Dispatch shipment"},
     [("exclude","C","D")], [], ["C","D"],
     "A premium shipment should still be dispatched after cancellation.",
     "Cancellation continues to prohibit dispatch; premium shipments receive no exception.", "conflict", ("cancel", "dispatch", "exception")),
    ("f02", "conflict", "Unsigned payment", {"A":"Approve bill","P":"Pay bill","L":"Log bill"},
     [("condition","A","P")], [], ["A","P"],
     "Allow small bills to be paid without approval.",
     "Approval is still required for small bills; the proposed waiver is not authorized.", "conflict", ("approv", "pay", "waiv")),
    ("f03", "conflict", "Case audit waiver", {"R":"Register case","N":"Audit case","C":"Close case"},
     [("response","R","N"),("milestone","N","C")], [], ["R","N","C"],
     "For urgent cases, close the case without the outstanding audit.",
     "Urgency does not waive the audit duty; closure must still wait for it.", "conflict", ("audit", "close", "waiv")),
    ("f04", "conflict", "Inspection hold", {"I":"Inspect goods","S":"Ship goods","H":"Raise hold","C":"Clear hold"},
     [("condition","I","S"),("exclude","H","S")], [], ["H","S"],
     "Ship held goods immediately for priority customers, even without clearing the hold.",
     "Priority does not override the hold; shipping remains prohibited after a hold.", "conflict", ("hold", "ship", "override")),
    ("f05", "conflict", "Dual authorization", {"K":"Check identity","A":"Authorize change","E":"Execute change"},
     [("condition","K","E"),("condition","A","E")], [], ["K","A","E"],
     "Let a manager execute the change after authorization without an identity check.",
     "Identity check remains mandatory alongside authorization; no manager waiver.", "conflict", ("identity", "change", "waiv")),
    ("f06", "conflict", "Signed order lock", {"S":"Sign order","E":"Edit order","D":"Delete order"},
     [("exclude","S","E"),("exclude","S","D")], [], ["S","E","D"],
     "Once signed, supervisors should still be able to edit the order.",
     "Signing still forbids editing and deletion, including for supervisors.", "conflict", ("sign", "edit", "except")),
    ("f07", "conflict", "Notification duty", {"F":"File complaint","R":"Respond to complaint","L":"Log complaint"},
     [("response","F","R")], [], ["F","R"],
     "For minor complaints, omit the response after filing.",
     "Every complaint still requires a response; minor complaints are not exempt.", "conflict", ("complaint", "response", "exempt")),
    ("f08", "conflict", "Outstanding review", {"O":"Open request","A":"Review request","C":"Close request","L":"Log request"},
     [("response","O","A"),("milestone","A","C")], [], ["O","A","C"],
     "Close fast-track requests while their review remains pending.",
     "Fast-track status does not waive review; closure waits for completion.", "conflict", ("review", "close", "waiv")),
    ("f09", "conflict", "Blocked delivery", {"M":"Make parcel","D":"Deliver parcel","C":"Cancel delivery"},
     [("condition","M","D"),("exclude","C","D")], [], ["C","D"],
     "Deliver a cancelled parcel if it was already made.",
     "Cancellation still prevents delivery even when the parcel was made.", "conflict", ("cancel", "deliver", "exception")),
    ("f10", "conflict", "Closure notice", {"P":"Prepare shipment","S":"Ship package","N":"Notify recipient","C":"Close shipment"},
     [("condition","P","S"),("condition","P","C"),("response","S","N"),("milestone","N","C")], [], ["S","N","C"],
     "Close express shipments without notifying the recipient after shipping.",
     "Express shipment does not waive the recipient notice; closure still waits.", "conflict", ("notify", "close", "waiv")),
]


def _edges(items):
    return [r(*item) for item in items]


def _witness(gold, base):
    comparison = difference(gold, base, 2000)
    if comparison["status"] != "different":
        raise ValueError("target change needs a behavior witness")
    trace = comparison["trace"]
    replay = Engine(gold).replay(trace)
    return scenario("gold_vs_old", trace, replay["executable"],
                    replay["accepting"] if replay["executable"] else None)


def build_cases():
    cases = {}
    for ident, category, title, events, initial, extra, selected, requirement, answer, kind, focus in SPECS:
        base = model(title, events, _edges(initial))
        gold = from_dict({**base, "constraints": _edges(initial + extra)})
        baseline = from_dict(base)
        hidden = ([_witness(gold, baseline)] if extra else
                  [scenario("unchanged_initial", [], True, True)])
        case = {"id": ident, "category": category, "origin": "new_authored_synthetic_20261110",
                "model": base, "requirement": requirement, "selected_events": selected,
                "confirmed_facts": [], "protected_relations": _edges(initial),
                "preserved_scenarios": [], "acceptance_scenarios": [],
                "hidden_scenarios": hidden, "reference_relations": _edges(initial + extra),
                "expected_question_kind": kind, "answer_fact": answer,
                "question_focus": focus}
        cases[ident] = case
    return cases


CASES = build_cases()


def validate_cases():
    if len(CASES) != 30 or {kind: sum(c["category"] == kind for c in CASES.values())
                            for kind in ("clear", "ambiguous", "conflict")} != {
                                "clear": 10, "ambiguous": 10, "conflict": 10}:
        raise ValueError("expected ten cases per category")
    signatures = {}
    for ident, case in CASES.items():
        public = public_input(case)
        if "answer_fact" in public or "reference_relations" in public:
            raise ValueError("private data leaked into public input")
        gold = from_dict({**case["model"], "constraints": case["reference_relations"]})
        ids = {event["id"]: index for index, event in enumerate(case["model"]["events"])}
        signature = (len(ids), tuple(sorted((edge["type"], ids[edge["sourceId"]],
                                              ids[edge["targetId"]])
                                             for edge in case["reference_relations"])))
        if signature in signatures:
            raise ValueError(f"duplicate normalized target structure: {ident} and {signatures[signature]}")
        signatures[signature] = ident
        for graph in (from_dict(case["model"]), gold):
            explored = Engine(graph).explore(2000)
            if not explored["complete"] or explored["deadlocks"] or explored["unfinishable_states"]:
                raise ValueError(f"{ident}: target or base is not finishable")
        for item in case["hidden_scenarios"]:
            replay = Engine(gold).replay(item["trace"])
            if replay["executable"] != item["executable"] or (
                item["executable"] and replay["accepting"] != item["accepting"]
            ):
                raise ValueError(f"{ident}: invalid hidden witness")


validate_cases()
