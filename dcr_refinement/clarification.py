"""Candidate validation, finite behavior witnesses, and explicit answer commits.

No provider, dataset, or filesystem dependency. Candidate generation is external.
"""

from collections import deque
from itertools import combinations

from .engine import Engine
from .model import from_dict
from .refinement import apply_patch, check_confirmed_scenarios, review


def difference(left, right, max_states=1000):
    """Compare executable finite traces and accepting prefixes, not all semantics."""
    if max_states < 1:
        raise ValueError("max_states must be positive")
    try:
        a, b = Engine(left), Engine(right)
    except ValueError as exc:
        return {"status": "unknown", "reason": str(exc)}
    if a.ids != b.ids:
        return {"status": "unknown", "reason": "event alignment required"}
    initial = (a.initial, b.initial)
    queue, seen = deque([(initial, [])]), {initial}
    truncated = False
    while queue:
        (sa, sb), trace = queue.popleft()
        if a.accepting(sa) != b.accepting(sb):
            return {"status": "different", "trace": trace,
                    "left": a.replay(trace), "right": b.replay(trace), "states": len(seen)}
        for event in sorted(a.ids):
            ea, eb = a.enabled(sa, event), b.enabled(sb, event)
            if ea != eb:
                witness = trace + [event]
                return {"status": "different", "trace": witness,
                        "left": a.replay(witness), "right": b.replay(witness), "states": len(seen)}
            if not ea:
                continue
            pair = (a.step(sa, event), b.step(sb, event))
            if pair not in seen:
                if len(seen) >= max_states:
                    truncated = True
                else:
                    seen.add(pair)
                    queue.append((pair, trace + [event]))
    return {"status": "unknown" if truncated else "equivalent",
            "states": len(seen), "scope": "finite executability and acceptance, same event IDs"}


def prepare(model, requirement, proposal, max_states=1000, protected=None, scenarios=None):
    candidates = proposal.get("candidates")
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
        raise ValueError("require one to three candidates")
    valid, invalid = [], []
    identifiers = [c.get("id") for c in candidates]
    if any(not isinstance(i, str) or not i or i in {"none", "unknown"} for i in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("candidate IDs must be unique, nonempty and not reserved")
    for item in candidates:
        try:
            if not isinstance(item.get("meaning"), str) or not item["meaning"].strip():
                raise ValueError("missing candidate meaning")
            evidence = item.get("evidence", "")
            if not evidence or evidence not in requirement:
                raise ValueError("evidence must be a literal requirement excerpt")
            candidate = apply_patch(model, item["patch"], protected)
            check_confirmed_scenarios(candidate, scenarios or [])
            verification = review(candidate, max_states)
            if verification["behavior_blockers"]:
                raise ValueError("candidate behavior is unsupported")
            result = verification["verification"]
            if result["deadlocks"] or result["unfinishable_states"]:
                raise ValueError("candidate has states unable to complete obligations")
            valid.append({**item, "model": candidate.to_dict(), "verification": verification})
        except (KeyError, TypeError, ValueError) as exc:
            invalid.append({"id": item.get("id"), "error": str(exc)})
    comparisons = []
    for a, b in combinations(valid, 2):
        comparisons.append({"left_id": a["id"], "right_id": b["id"],
                            **difference(from_dict(a["model"]), from_dict(b["model"]), max_states)})
    status = "needs_review"
    if any(c["status"] == "different" for c in comparisons):
        status = "awaiting_answer"
    elif comparisons and all(c["status"] == "equivalent" for c in comparisons):
        status = "no_behavior_difference"
    return {"status": status, "original_model": model.to_dict(), "requirement": requirement,
            "generic_question": proposal.get("question", ""), "candidates": valid,
            "invalid_candidates": invalid, "comparisons": comparisons,
            "protected": protected or [], "confirmed_scenarios": scenarios or []}


def question(session, guided=True):
    result = {"question": session["generic_question"],
              "events": session["original_model"]["events"],
              "options": [{"id": c["id"], "meaning": c["meaning"]} for c in session["candidates"]],
              "fallback_options": ["none", "unknown"]}
    if guided:
        result["verified_behavior_examples"] = [c for c in session["comparisons"] if c["status"] == "different"]
    return result


def answer(session, choice, user_answer, max_states=1000):
    if not isinstance(user_answer, str) or not user_answer.strip():
        raise ValueError("record the actual user answer")
    record = {"question": question(session), "answer": user_answer, "choice": choice}
    if choice in {"none", "unknown"}:
        return {"status": "deferred", "model": session["original_model"], "record": record}
    if session["status"] != "awaiting_answer":
        raise ValueError("session is not ready for a behavior-grounded answer")
    selected = next((c for c in session["candidates"] if c["id"] == choice), None)
    if selected is None:
        raise ValueError("unknown candidate ID")
    model = apply_patch(from_dict(session["original_model"]), selected["patch"], session["protected"])
    check_confirmed_scenarios(model, session["confirmed_scenarios"])
    verification = review(model, max_states)
    check = verification["verification"]
    if check is None or not check["complete"] or check["deadlocks"] or check["unfinishable_states"]:
        return {"status": "needs_review", "model": session["original_model"], "record": record,
                "verification": verification}
    record.update({"confirmed_rule": selected["meaning"], "patch": selected["patch"]})
    return {"status": "applied", "model": model.to_dict(), "record": record, "verification": verification}
