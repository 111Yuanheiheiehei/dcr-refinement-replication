"""Traceable core-DCR projections from selected 000-046 source clauses.

These are derived local fixtures, never full replacements for the source graphs.
"""

import argparse
from pathlib import Path

from .agent_cases import model, relation, scenario
from .agent_workflow import public_input
from .dataset import discover, load_model, reference_path, sha256
from .engine import Engine
from .model import from_dict
from .runner import new_run, write_json


# Every quote is literal source text. Each target edge also exists unguarded in
# the original XML; the extracted fragment deliberately omits other semantics.
SPECS = {
    "000": {
        "quotes": ("First the user enters the metadata for the document to be created.",
                   "Then the robot merge the document using the dynamic effect DCR.Documotor."),
        "relations": (("condition", "Parameters", "FletBrev"),),
        "limits": "Only metadata-before-merge. The optional-view wording conflicts with other source edges; effect, values and view are excluded.",
    },
    "001": {
        "quotes": ("The user enters a phone number and a message.",
                   "Once done the Robot invokes the dynamic effect DCR.Sample.GatewayAPI"),
        "relations": (("condition", "Activity2", "Activity3"),),
        "limits": "Only prepare-before-send; SMS payload and effect execution are excluded.",
    },
    "003": {
        "quotes": ("The user enters a City.",
                   "Then the Robot lookup the temperature by invoking the effect DCR.Sample.Weather."),
        "relations": (("condition", "City", "FetchTemperature"),),
        "limits": "Only city-before-lookup; returned temperature and effect are excluded.",
    },
    "004": {
        "quotes": ("First the user must fill out the form with the id of the case",
                   "Once done the robot executed the effect WZ.GetDocumentLink"),
        "relations": (("condition", "Activity9", "GetDocumentLink"),),
        "limits": "Only form-before-link retrieval; document API payloads and success branch are excluded.",
    },
    "005": {
        "quotes": ("The the robot lookup the CVR Number using the DCR.CVRLookup effect.",
                   "Using the company name a new case is created in WorkZone using the WZ.CreateEntity effect."),
        "relations": (("condition", "CVRLookup", "CreateCase"),),
        "limits": "Only lookup-before-case creation; company data and error/timeout branches are excluded.",
    },
    "006": {
        "quotes": ("First the user fill out the input form with Case.ID and State.",
                   "Then WZ.Validatentities is invoked by the robot."),
        "relations": (("condition", "UserForm", "validateEntities"),),
        "limits": "Only form-before-validation; service result and input values are excluded.",
    },
    "007": {
        "quotes": ("First the user enters the id of the WorkZone case in Case.ID.",
                   "Then the robot retrieves properties from WorkZone using WZ.GetEntity."),
        "relations": (("condition", "CaseID", "GetEntity"),),
        "limits": "Only case-ID-before-retrieval; returned properties and title update are excluded.",
    },
    "009": {
        "quotes": ("First the user must enter the id of the WorkZone case, Case.ID.",
                   "Once entered the robot retrieves the title of the case using the WZ.GetValue effect."),
        "relations": (("condition", "wzcase", "TestWorkZoneGetValue"),),
        "limits": "Only case-ID-before-title lookup; returned title value is excluded.",
    },
    "012": {
        "quotes": ("First the user enters the Danish CVR number",
                   "Then the Robot automatically executed the activity \"lookup CVR number\""),
        "relations": (("condition", "CVRNumber", "lookup"),),
        "limits": "Only number-before-lookup; service success/failure and guarded include/exclude are excluded.",
    },
    "029": {
        "quotes": ("but if approved, the report can not be submitted again or subsequently rejected",),
        "relations": (("exclude", "Activity2", "Activity0"),
                      ("exclude", "Activity2", "Activity1")),
        "limits": "Only post-approval prohibition; payout, bank transfer and deadlines are excluded.",
    },
    "032": {
        "quotes": ("A response arrow from each field ensures that Rest amount is executed, and thus re-calculated, whenever a value is changed.",),
        "relations": (("response", "Line1", "Validation"),),
        "limits": "Only recalculation obligation after Line1; numeric subtraction and other fields are excluded.",
    },
    "033": {
        "quotes": ("Only approved reports are paid out",),
        "relations": (("condition", "Approve", "Payout"),),
        "limits": "Only approval-before-payment; separation of duties and resource expressions are excluded.",
    },
    "039": {
        "quotes": ("If the agent has completed his additional support and the clerk has issued the money order, the claim is closed.",),
        "relations": (("condition", "Activity6", "Activity8"),
                      ("condition", "Activity7", "Activity8")),
        "limits": "Only two prerequisites for closure; role allocation, parallel execution and nested tasks are excluded.",
    },
    "040": {
        "quotes": ("If that happens, another expert has to be asked",),
        "relations": (("response", "Activity10", "Activity8"),),
        "limits": "Only the fallback obligation after a no-response event; timeout detection and subprocess looping are excluded.",
    },
}

ALREADY_SCREENED = {"034", "037", "038"}
EXPLICIT_CLAUSES = {"029", "032", "033", "040"}
EXCLUSIONS = {
    "010": "deadline arithmetic and WorkZone value transfer are the main semantics",
    "011": "the current-title lookup is explicitly optional; local intent needs adjudication",
    "013": "main model lacks a constraints list; cannot verify a source edge",
    "014": "near-duplicate of 009's Case ID -> GetValue sequence; keep as a duplicate-control candidate",
    "016": "deadline transfer depends on values and timed relations",
    "017": "multi-instance subprocess spawning is essential to the described behavior",
    "018": "list/choice-field data propagation is the main semantics",
    "019": "floor/ceiling of durations is numeric computation",
    "020": "date/duration attribute computation is the main semantics",
    "024": "computed deadlines and DMN branches are the main semantics",
    "025": "age/country DMN decision is the main semantics",
    "026": "working-day time semantics is the main comparison",
    "027": "logical include and its guard are not implemented by the core engine",
    "028": "CPR-to-date computation is the main semantics",
    "030": "data-dependent approvals, timed rules and guarded branches are central",
    "036": "legal eligibility and exception logic cannot be certified by a two-event projection",
    "041": "weekly repetition and deadline behavior require timed DCR semantics",
    "042": "nesting/subprocess behavior is the main subject",
    "044": "date arithmetic and a timed response are the main semantics",
    "045": "date arithmetic and a timed response are the main semantics",
}


def _scenarios(relations: tuple[tuple[str, str, str], ...]) -> tuple[list[dict], list[dict], list[dict]]:
    kinds = {kind for kind, _, _ in relations}
    if kinds == {"condition"}:
        target = relations[0][2]
        if any(end != target for _, _, end in relations):
            raise ValueError("condition fragment must share a target")
        sources = [source for _, source, _ in relations]
        public = [{**scenario("target_without_prerequisites", [target], False), "blocked_index": 0}]
        preserved = [scenario("all_prerequisites_then_target", [*sources, target], True, True)]
        hidden = [{**scenario(f"missing_{source}", [*[
            other for other in sources if other != source], target], False),
                   "blocked_index": len(sources) - 1} for source in sources]
        return public, preserved, hidden
    if kinds == {"exclude"}:
        source = relations[0][1]
        if any(start != source for _, start, _ in relations):
            raise ValueError("exclude fragment must share a source")
        targets = [target for _, _, target in relations]
        public = [{**scenario("first_excluded", [source, targets[0]], False), "blocked_index": 1}]
        preserved = [scenario("targets_before_exclusion", [*targets, source], True, True)]
        hidden = [{**scenario(f"excluded_{target}", [source, target], False),
                   "blocked_index": 1} for target in targets[1:]]
        return public, preserved, hidden
    if len(relations) == 1 and relations[0][0] == "response":
        _, source, target = relations[0]
        return ([scenario("new_pending_duty", [source], True, False)],
                [scenario("duty_completed", [source, target], True, True)],
                [scenario("fresh_duty_after_repeat", [source, target, source], True, False)])
    raise ValueError("unsupported local projection pattern")


def build_curated_cases(root: Path) -> tuple[dict, list[dict]]:
    inventory = [item for item in discover(root) if item.id[:3].isdigit()
                 and int(item.id[:3]) <= 46]
    found = {item.id[:3] for item in inventory}
    if found != set(SPECS) | ALREADY_SCREENED | set(EXCLUSIONS):
        raise ValueError("000-046 inventory changed; review screening decisions before rebuilding")
    cases, screening = {}, []
    for item in inventory:
        key = item.id[:3]
        if key in ALREADY_SCREENED:
            screening.append({"case_id": item.id, "decision": "already_screened_full_model_local_clause",
                              "reason": "Use the existing 034/037/038 real-case protocol; not duplicated here."})
            continue
        if key in EXCLUSIONS:
            screening.append({"case_id": item.id, "decision": "excluded_from_core_projection",
                              "reason": EXCLUSIONS[key]})
            continue
        spec = SPECS[key]
        if item.issues or item.text is None:
            raise ValueError(f"{key}: main source pair is not unambiguous")
        source_text = item.text.read_text(encoding="utf-8-sig")
        if any(quote not in source_text for quote in spec["quotes"]):
            raise ValueError(f"{key}: literal source evidence missing")
        source_model_path = reference_path(item)
        source_model = load_model(source_model_path)
        ids = {event.id: event.label for event in source_model.events}
        selected = list(dict.fromkeys(event for _, source, target in spec["relations"]
                                      for event in (source, target)))
        if any(event not in ids for event in selected):
            raise ValueError(f"{key}: selected event missing from source model")
        for kind, source, target in spec["relations"]:
            if not any(r.type == kind and r.source == source and r.target == target
                       and not (r.guard or r.time or r.expression) for r in source_model.relations):
                raise ValueError(f"{key}: selected unguarded source relation missing")
        relations = [relation(*triple) for triple in spec["relations"]]
        base = model(f"{key} local projection", {event: ids[event] for event in selected}, [])
        public, preserved, hidden = _scenarios(spec["relations"])
        gold = from_dict({**base, "constraints": relations})
        initial = from_dict(base)
        for graph in (initial, gold):
            exploration = Engine(graph).explore(1000)
            if not exploration["complete"] or exploration["deadlocks"] or exploration["unfinishable_states"]:
                raise ValueError(f"{key}: projected graph fails bounded DCR validation")
        for expectation in public + preserved + hidden:
            actual = Engine(gold).replay(expectation["trace"])
            if actual["executable"] != expectation["executable"] or (
                "accepting" in expectation and actual["accepting"] != expectation["accepting"]
            ) or ("blocked_index" in expectation and actual["blocked_index"] != expectation["blocked_index"]):
                raise ValueError(f"{key}: target graph fails {expectation['id']}")
        if not any((Engine(initial).replay(expectation["trace"])["executable"] !=
                    expectation["executable"] or
                    ("accepting" in expectation and Engine(initial).replay(
                        expectation["trace"])["accepting"] != expectation["accepting"]))
                   for expectation in public):
            raise ValueError(f"{key}: public check does not distinguish the target relation")
        evidence = " ".join(spec["quotes"])
        quality = ("explicit_local_relation" if key in EXPLICIT_CLAUSES else
                   "sequential_projection_needs_adjudication")
        case = {"model": base, "requirement": evidence, "selected_events": selected,
                "confirmed_facts": [], "protected_relations": [],
                "preserved_scenarios": preserved, "acceptance_scenarios": public,
                "hidden_scenarios": hidden, "reference_relations": relations,
                "quality_status": quality,
                "provenance": {"source_case_id": item.id,
                               "text_path": str(item.text.resolve()), "text_sha256": sha256(item.text),
                               "model_path": str(source_model_path.resolve()),
                               "model_sha256": sha256(source_model_path),
                               "source_quotes": list(spec["quotes"]),
                               "selected_source_relations": relations,
                               "projection": "selected events/relations only; all selected events initially included",
                               "limitations": spec["limits"], "quality_status": quality}}
        public_input(case)
        cases[key] = case
        screening.append({"case_id": item.id, "decision": "derived_local_projection",
                          "quality_status": quality,
                          "relation_count": len(relations), "evidence": list(spec["quotes"]),
                          "limitations": spec["limits"]})
    return cases, screening


def export_curated(root: Path, output: Path) -> Path:
    cases, screening = build_curated_cases(root)
    directory = new_run(output, "curated_000_046")
    write_json(directory / "screening.json", screening)
    write_json(directory / "manifest.json", {"source_root": str(root.resolve()),
               "scope": "derived local core-DCR projections, not original whole-model gold",
               "case_ids": sorted(cases), "screened_count": len(screening),
               "source_hashes": {key: {name: case["provenance"][name] for name in
                               ("text_sha256", "model_sha256")} for key, case in cases.items()}})
    for key, case in cases.items():
        write_json(directory / key / "public_input.json", public_input(case))
        write_json(directory / key / "private_evaluation.json",
                   {name: case[name] for name in ("reference_relations", "hidden_scenarios", "provenance")})
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Create traceable local DCR projections for 000-046")
    parser.add_argument("--data", type=Path, default=Path("data/normal"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    print(export_curated(args.data, args.output).resolve())


if __name__ == "__main__":
    main()
