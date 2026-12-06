"""Three bounded LLM roles around the deterministic DCR patch and verifier."""

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .behavior_diagnostics import check_permanent_exclusions, new_obligation_witnesses
from .intent_reasoning import validate_decision_record
from .model import behavior_blockers, from_dict, normalize_relations, structural_issues
from .refinement import apply_patch, check_confirmed_scenarios, review


PROMPT_ROOT = Path(__file__).parent / "prompts"
DECISIONS = {"accept", "retry_edit", "retry_intent", "ask_user"}
RELATION_TYPES = ("condition", "milestone", "response", "include", "exclude")


def fingerprint(model: dict) -> str:
    raw = json.dumps(model, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def public_input(case: dict) -> dict:
    """Keep private evaluation fields out of all inference requests."""
    keys = ("model", "requirement", "selected_events", "requested_new_events", "confirmed_facts",
            "protected_relations", "preserved_scenarios", "acceptance_scenarios",
            "permanent_exclusions")
    value = {key: case.get(key, [] if key != "requirement" else "") for key in keys}
    model = from_dict(value["model"])
    if structural_issues(model) or behavior_blockers(model):
        raise ValueError("workflow requires a supported, explicit initial DCR model")
    ids = {event.id for event in model.events}
    if not isinstance(value["requirement"], str) or not value["requirement"].strip():
        raise ValueError("requirement must be nonempty")
    if not isinstance(value["selected_events"], list) or any(
        not isinstance(ident, str) or ident not in ids for ident in value["selected_events"]
    ):
        raise ValueError("selected_events must refer to model event IDs")
    new_ids = value["requested_new_events"]
    if not isinstance(new_ids, list) or any(not isinstance(ident, str) or not ident.strip()
                                            for ident in new_ids) or len(new_ids) != len(set(new_ids)) or set(new_ids) & ids:
        raise ValueError("requested_new_events must be unique, nonempty IDs absent from the initial model")
    if not isinstance(value["confirmed_facts"], list) or any(
        not isinstance(fact, str) or not fact.strip() for fact in value["confirmed_facts"]
    ):
        raise ValueError("confirmed_facts must be nonempty strings")
    _validate_scenarios(value["preserved_scenarios"], ids)
    _validate_scenarios(value["acceptance_scenarios"], ids | set(new_ids))
    rules = value["permanent_exclusions"]
    if not isinstance(rules, list) or any(
        not isinstance(rule, dict) or set(rule) != {"after", "event"} or
        rule["after"] not in ids | set(new_ids) or rule["event"] not in ids | set(new_ids)
        for rule in rules
    ):
        raise ValueError("permanent_exclusions require known after/event IDs")
    if not isinstance(value["protected_relations"], list) or not set(
        normalize_relations(value["protected_relations"])
    ).issubset(model.relations):
        raise ValueError("protected relations must exist in the initial model")
    check_confirmed_scenarios(model, value["preserved_scenarios"])
    value["model"] = model.to_dict()
    value["base_version"] = fingerprint(value["model"])
    return value


def _validate_scenarios(scenarios: list, ids: set[str]) -> None:
    if not isinstance(scenarios, list):
        raise ValueError("scenarios must be a list")
    for item in scenarios:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
            raise ValueError("scenario requires an ID")
        if not isinstance(item.get("trace"), list) or any(
            not isinstance(event, str) or event not in ids for event in item["trace"]
        ):
            raise ValueError("scenario trace contains unknown events")
        if type(item.get("executable")) is not bool:
            raise ValueError("scenario executable must be boolean")
        if "accepting" in item and (not item["executable"] or type(item["accepting"]) is not bool):
            raise ValueError("accepting must be boolean on an executable scenario")
        if "blocked_index" in item and (item["executable"] or
                type(item["blocked_index"]) is not int or
                not 0 <= item["blocked_index"] < len(item["trace"])):
            raise ValueError("blocked_index requires a valid blocked step on a negative scenario")


def _context(case: dict) -> str:
    return "\n".join([case["requirement"], *case["confirmed_facts"]])


def _intent(response: dict, case: dict, options: dict | None = None,
            structured_reasoning: bool = False) -> dict:
    status = response.get("status")
    if status not in {"clear", "needs_user"}:
        raise ValueError("intent status must be clear or needs_user")
    decision_record = (validate_decision_record(response, case, options or {},
                                                status == "needs_user")
                       if structured_reasoning else None)
    if status == "needs_user":
        question = response.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("unclear intent requires a concrete question")
        return {"status": status, "question": question,
                "question_kind": response.get("question_kind"),
                "unknowns": response.get("unknowns", []),
                "decision_record": decision_record}
    goal = response.get("goal")
    evidence = response.get("evidence")
    if not isinstance(goal, str) or not goal.strip() or not isinstance(evidence, list) or not evidence:
        raise ValueError("clear intent requires goal and evidence")
    if any(not isinstance(q, str) or not q or q not in _context(case) for q in evidence):
        raise ValueError("intent evidence must quote the requirement or confirmed facts")
    scenarios = response.get("scenarios", [])
    valid_ids = {event["id"] for event in case["model"]["events"]} | set(case["requested_new_events"])
    _validate_scenarios(scenarios, valid_ids)
    return {"status": status, "goal": goal, "evidence": evidence,
            "preserve": response.get("preserve", []), "unknowns": response.get("unknowns", []),
            "scenarios": scenarios, "decision_record": decision_record}


def validate_candidate(case: dict, scenarios: list[dict], response: dict, max_states: int) -> dict:
    if response.get("base_version") != case["base_version"]:
        return {"status": "rejected", "reason": "patch base_version mismatch"}
    patch = response.get("patch")
    if not isinstance(patch, dict) or not isinstance(patch.get("operations"), list):
        return {"status": "rejected", "reason": "patch.operations list required"}
    if any(not isinstance(op, dict) or not isinstance(op.get("evidence"), str)
           or not op["evidence"].strip() or op["evidence"] not in _context(case)
           for op in patch["operations"]):
        return {"status": "rejected", "reason": "patch operations need literal source evidence"}
    try:
        model = apply_patch(from_dict(case["model"]), patch, case["protected_relations"])
        missing_new = set(case["requested_new_events"]) - {event.id for event in model.events}
        if missing_new:
            raise ValueError("patch omitted requested new events: " + ", ".join(sorted(missing_new)))
        checks = review(model, max_states)
        if checks["structural_issues"] or checks["behavior_blockers"]:
            raise ValueError("unsupported or structurally invalid candidate")
        check_confirmed_scenarios(model, case["preserved_scenarios"])
        check_confirmed_scenarios(model, case["acceptance_scenarios"])
        check_confirmed_scenarios(model, scenarios)
        permanent = check_permanent_exclusions(model, case["permanent_exclusions"], max_states)
        if permanent["status"] == "violated":
            raise ValueError("permanent exclusion violated: " +
                             " -> ".join(permanent["trace"]))
        if permanent["status"] == "unknown":
            raise ValueError("permanent exclusion check incomplete")
        exploration = checks["verification"]
        if not exploration["complete"] or exploration["deadlocks"] or exploration["unfinishable_states"]:
            raise ValueError("verification incomplete or pending obligations cannot finish")
    except (KeyError, TypeError, ValueError) as exc:
        return {"status": "rejected", "reason": str(exc)}
    diagnostics = new_obligation_witnesses(from_dict(case["model"]), model,
                                           max_pairs=max_states)
    return {"status": "verified", "model": model.to_dict(), "checks": checks,
            "permanent_exclusions": permanent,
            "obligation_diagnostics": diagnostics,
            "operations": len(patch["operations"])}


def checked_single_relation_options(case: dict, scenarios: list[dict], max_states: int) -> list[dict]:
    """Find locally feasible one-edge repairs using only public facts and tests."""
    if len(case["selected_events"]) != 2 or len(set(case["selected_events"])) != 2:
        return []
    a, b = case["selected_events"]
    existing = set(from_dict(case["model"]).relations)
    options = []
    for source, target in ((a, b), (b, a)):
        for kind in RELATION_TYPES:
            relation = {"type": kind, "sourceId": source, "targetId": target}
            if next(iter(normalize_relations([relation]))) in existing:
                continue
            proposal = {"base_version": case["base_version"], "patch": {"operations": [
                {"op": "add_relation", "relation": relation, "evidence": case["requirement"]}]}}
            if validate_candidate(case, scenarios, proposal, max_states)["status"] == "verified":
                options.append(relation)
    return options


def checked_pair_relation_options(case: dict, scenarios: list[dict], max_states: int) -> list[dict]:
    """Check uniform two-edge fan-in/fan-out edits using public facts only."""
    events = case["selected_events"]
    if len(events) != 3 or len(set(events)) != 3:
        return []
    existing = set(from_dict(case["model"]).relations)
    options = []
    for pivot in events:
        others = [event for event in events if event != pivot]
        for shape in ("one_source", "one_target"):
            for kind in RELATION_TYPES:
                pairs = ([(pivot, target) for target in others] if shape == "one_source"
                         else [(source, pivot) for source in others])
                relations = [{"type": kind, "sourceId": source, "targetId": target}
                             for source, target in pairs]
                if any(next(iter(normalize_relations([relation]))) in existing
                       for relation in relations):
                    continue
                operations = [{"op": "add_relation", "relation": relation,
                               "evidence": case["requirement"]} for relation in relations]
                proposal = {"base_version": case["base_version"],
                            "patch": {"operations": operations}}
                if validate_candidate(case, scenarios, proposal, max_states)["status"] == "verified":
                    options.append({"name": f"{shape}_{pivot}_{kind}",
                                    "operations": operations})
    return options


def _check_behavioral_branch(task: tuple) -> tuple:
    name, meaning, operations, case, scenarios, max_states = task
    proposal = {"base_version": case["base_version"], "patch": {"operations": operations}}
    return name, meaning, operations, validate_candidate(case, scenarios, proposal, max_states)


def checked_three_event_templates(case: dict, scenarios: list[dict], max_states: int,
                                  parallel: bool = False) -> dict:
    """Contrast two- or three-event interpretations without a reference graph."""
    events = case["selected_events"]
    if len(events) not in {2, 3} or len(set(events)) != len(events):
        return {"options": [], "contrast": None, "pairwise_contrasts": [],
                "branch_checks": [], "verification_mode": "none"}
    if len(events) == 2:
        trigger, resolution = events
        templates = (
            ("optional_order", "Resolution is allowed only after trigger; no new duty",
             (("condition", trigger, resolution),)),
            ("fresh_obligation", "Trigger requires resolution even if no later action occurs",
             (("response", trigger, resolution),)),
            ("post_trigger_exclusion", "Resolution is forbidden after trigger",
             (("exclude", trigger, resolution),)),
        )
        contrast_names = ("optional_order", "fresh_obligation")
    else:
        trigger, resolution, target = events
        templates = (
            ("pause_resume", "Target is unavailable after trigger until resolution; no new duty",
             (("exclude", trigger, target), ("include", resolution, target))),
            ("fresh_obligation", "Trigger requires resolution even if target never occurs",
             (("response", trigger, resolution), ("milestone", resolution, target))),
            ("dual_post_exclusion", "Both other activities are forbidden after trigger",
             (("exclude", trigger, resolution), ("exclude", trigger, target))),
        )
        contrast_names = ("pause_resume", "fresh_obligation")
    tasks = [("no_change", "Advisory only; no DCR control change", [],
              case, scenarios, max_states)]
    for name, meaning, relations in templates:
        operations = [{"op": "add_relation",
                       "relation": {"type": kind, "sourceId": source, "targetId": destination},
                       "evidence": case["requirement"]}
                      for kind, source, destination in relations]
        tasks.append((name, meaning, operations, case, scenarios, max_states))
    started = time.perf_counter()
    if parallel:
        with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
            checked = list(executor.map(_check_behavioral_branch, tasks))
    else:
        checked = [_check_behavioral_branch(task) for task in tasks]
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    options, models, branch_checks = [], {}, []
    for name, meaning, operations, result in checked:
        branch_checks.append({"name": name, "status": result["status"],
                              "reason": result.get("reason")})
        if result["status"] == "verified":
            options.append({"name": name, "meaning": meaning, "operations": operations})
            models[name] = from_dict(result["model"])
    contrast = None
    from .clarification import difference
    if all(name in models for name in contrast_names):
        comparison = difference(models[contrast_names[0]], models[contrast_names[1]], max_states)
        contrast = {key: comparison.get(key) for key in ("status", "trace", "left", "right")
                   if key in comparison}
    pairwise = []
    for index, left in enumerate(options):
        for right in options[index + 1:]:
            comparison = difference(models[left["name"]], models[right["name"]], max_states)
            pairwise.append({"left_option": left["name"], "right_option": right["name"],
                             **{key: comparison.get(key) for key in
                                ("status", "trace", "left", "right") if key in comparison}})
    return {"options": options, "contrast": contrast, "pairwise_contrasts": pairwise,
            "branch_checks": branch_checks,
            "verification_mode": "process_pool" if parallel else "sequential",
            "verification_ms": elapsed_ms}


def _instructions(role: str) -> str:
    semantics = (PROMPT_ROOT / "semantics.txt").read_text(encoding="utf-8")
    role_text = (PROMPT_ROOT / ("agent_" + role + ".txt")).read_text(encoding="utf-8")
    return semantics + "\n" + role_text


def run_case(provider, case: dict, max_revisions: int = 1, max_states: int = 1000,
             show_obligation_witnesses: bool = True,
             forward_reviewer_feedback: bool = True,
             grounded_relation_hints: bool = False,
             behavioral_templates: bool = False,
             review_questions: bool = False,
             structured_reasoning: bool = False,
             parallel_candidates: bool = False) -> dict:
    """No model is committed unless the tool gate and reviewer both accept it."""
    if not isinstance(max_revisions, int) or not 0 <= max_revisions <= 3:
        raise ValueError("max_revisions must be in [0,3]")
    case = public_input(case)
    templates = (checked_three_event_templates(case, [], max_states, parallel_candidates)
                 if behavioral_templates else {"options": [], "contrast": None})
    transcript, usage = [], {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def call(role: str, payload: dict) -> dict:
        instructions = _instructions(role)
        if role == "intent" and structured_reasoning:
            instructions += "\n" + (PROMPT_ROOT / "intent_decision_record.txt").read_text(encoding="utf-8")
        request = {"stage": role, "instructions": instructions, **payload}
        response = provider.call(request)
        if not isinstance(response, dict):
            raise ValueError("provider response must be an object")
        transcript.append({"role": role, "request": request, "response": response})
        usage["calls"] += 1
        for key in ("input_tokens", "output_tokens"):
            usage[key] += response.get("usage", {}).get(key) or 0
        return response

    intent_feedback = None
    edit_feedback = None
    intent = None
    selected_expected = None
    for attempt in range(max_revisions + 1):
        if intent is None:
            for format_attempt in range(2 if grounded_relation_hints else 1):
                raw_intent = call("intent", {"case": case, "feedback": intent_feedback,
                                             "behavioral_options": templates})
                try:
                    intent = _intent(raw_intent, case, templates, structured_reasoning)
                    break
                except ValueError as exc:
                    if not grounded_relation_hints:
                        raise
                    intent_feedback = {"validation_error": str(exc),
                                       "instruction": "Copy evidence exactly from requirement or confirmed facts."}
                    if format_attempt == 1:
                        return {"status": "rejected", "reason": intent_feedback,
                                "model": case["model"], "base_version": case["base_version"],
                                "transcript": transcript, "usage": usage}
            if intent["status"] == "needs_user":
                question = intent["question"]
                question_kind = intent.get("question_kind")
                if review_questions:
                    audit = call("question_review", {"case": case, "proposed_question": question,
                                                     "proposed_question_kind": question_kind,
                                                     "decision_record": intent["decision_record"],
                                                     "behavioral_options": templates})
                    if audit.get("decision") not in {"approve", "revise", "unnecessary"}:
                        return {"status": "rejected", "reason": "invalid question review",
                                "model": case["model"], "base_version": case["base_version"],
                                "transcript": transcript, "usage": usage}
                    if audit["decision"] == "unnecessary":
                        reason = audit.get("reason")
                        if not isinstance(reason, str) or not reason.strip():
                            return {"status": "rejected", "reason": "question review needs a reason",
                                    "model": case["model"], "base_version": case["base_version"],
                                    "transcript": transcript, "usage": usage}
                        intent = None
                        intent_feedback = {"unnecessary_question": reason,
                                           "instruction": "Re-read the literal requirement. If it selects one behavior, return clear with exact evidence; otherwise explain the remaining ambiguity."}
                        continue
                    if audit["decision"] == "revise":
                        revised = audit.get("question")
                        if not isinstance(revised, str) or not revised.strip():
                            return {"status": "rejected", "reason": "question review needs a revised question",
                                    "model": case["model"], "base_version": case["base_version"],
                                    "transcript": transcript, "usage": usage}
                        question = revised
                        question_kind = audit.get("question_kind", question_kind)
                return {"status": "needs_user", "question": question,
                        "question_kind": question_kind,
                        "decision_record": intent["decision_record"],
                        "model": case["model"], "base_version": case["base_version"],
                        "transcript": transcript, "usage": usage}
            intent_checks = [{key: value for key, value in example.items() if key != "accepting"}
                             for example in intent["scenarios"]]
            if behavioral_templates:
                templates = checked_three_event_templates(case, intent_checks, max_states,
                                                          parallel_candidates)
        edit = call("edit", {"case": case, "intent": intent, "feedback": edit_feedback,
                             "behavioral_options": templates})
        patch = edit.get("patch")
        if selected_expected is not None and (
                not isinstance(patch, dict) or patch.get("operations") != selected_expected):
            candidate = {"status": "rejected", "reason": "edit differs from reviewer-selected checked patch"}
        else:
            # An inferred completion judgment must not become a user-confirmed duty.
            candidate = validate_candidate(case, intent_checks, edit, max_states)
        options = (checked_single_relation_options(case, intent_checks, max_states)
                   if grounded_relation_hints and candidate["status"] == "rejected"
                   and attempt < max_revisions else [])
        pair_options = (checked_pair_relation_options(case, intent_checks, max_states)
                        if grounded_relation_hints and candidate["status"] == "rejected"
                        and attempt < max_revisions else [])
        reviewer_result = dict(candidate)
        if not show_obligation_witnesses:
            reviewer_result.pop("obligation_diagnostics", None)
        decision = call("review", {"case": case, "intent": intent, "edit": edit,
                                   "tool_result": reviewer_result,
                                   "tool_checked_alternatives": options,
                                   "tool_checked_pair_options": pair_options,
                                   "behavioral_options": templates})
        action = decision.get("decision")
        if action not in DECISIONS or not isinstance(decision.get("reason"), str):
            raise ValueError("reviewer must return decision and reason")
        can_ask = (candidate["status"] == "verified" or
                   (candidate["status"] == "rejected" and
                    decision.get("question_kind") == "conflict" and
                    bool(case["protected_relations"])))
        transcript[-1]["effective_decision"] = (action if candidate["status"] == "verified" or
                                                 (action == "ask_user" and can_ask and
                                                  isinstance(decision.get("question"), str) and
                                                  decision["question"].strip()) else "retry_edit")
        if candidate["status"] == "verified" and action == "accept":
            return {"status": "applied", "model": candidate["model"],
                    "base_version": case["base_version"], "new_version": fingerprint(candidate["model"]),
                    "intent": intent, "tool_result": candidate, "transcript": transcript, "usage": usage}
        if action == "ask_user" and can_ask and isinstance(decision.get("question"), str) and decision["question"].strip():
            return {"status": "needs_user", "question": decision.get("question", decision["reason"]),
                    "question_kind": decision.get("question_kind"),
                    "model": case["model"], "base_version": case["base_version"],
                    "transcript": transcript, "usage": usage}
        if candidate["status"] == "verified" and action == "retry_intent":
            intent, intent_feedback = None, decision["reason"]
        else:
            selected = next((option for option in pair_options + templates["options"]
                             if option["name"] == decision.get("selected_checked_option")), None)
            selected_expected = selected["operations"] if selected and forward_reviewer_feedback else None
            edit_feedback = {"tool_rejection": candidate.get("reason"),
                             "reviewer_suggestion": (decision["reason"] if forward_reviewer_feedback
                                                     and not options and not pair_options else None),
                             "reviewer_selected_option": (selected if forward_reviewer_feedback
                                                          else None),
                             "tool_checked_alternatives": options,
                             "tool_checked_pair_options": pair_options,
                             "tool_checked_templates": templates["options"]}
    return {"status": "rejected", "reason": edit_feedback or intent_feedback or "revision budget exhausted",
            "model": case["model"], "base_version": case["base_version"],
            "transcript": transcript, "usage": usage}
