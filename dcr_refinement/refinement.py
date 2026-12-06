"""Transactional local patches and deterministic tool-based review."""

import copy
from dataclasses import replace

from .engine import Engine
from .model import Marking, Model, behavior_blockers, from_dict, normalize_relations, structural_issues


def review(model: Model, max_states: int = 1000) -> dict:
    issues = structural_issues(model)
    blockers = behavior_blockers(model)
    return {"structural_issues": issues, "behavior_blockers": blockers,
            "verification": None if blockers else Engine(model).explore(max_states)}


def check_confirmed_scenarios(model: Model, scenarios: list[dict]) -> None:
    """Public, user-confirmed regression checks use stable model event IDs."""
    if not scenarios:
        return
    engine = Engine(model)
    for scenario in scenarios:
        trace = scenario["trace"]
        if any(e not in engine.ids for e in trace):
            raise ValueError(f"confirmed scenario has unknown event: {scenario['id']}")
        actual = engine.replay(trace)
        if actual["executable"] != scenario["executable"] or (
            scenario["executable"] and "accepting" in scenario
            and actual["accepting"] != scenario["accepting"]
        ) or (
            "blocked_index" in scenario and actual["blocked_index"] != scenario["blocked_index"]
        ):
            raise ValueError(f"confirmed scenario failed: {scenario['id']}")


def apply_patch(model: Model, patch: dict, protected: list[dict] | None = None) -> Model:
    operations = patch.get("operations")
    if not isinstance(operations, list):
        raise ValueError("patch requires an operations list")
    candidate = copy.deepcopy(model)
    for op in operations:
        if not isinstance(op.get("evidence"), str) or not op["evidence"].strip():
            raise ValueError("every operation requires nonempty evidence")
        action = op.get("op")
        if action in {"add_relation", "remove_relation"}:
            relations = normalize_relations([op["relation"]])
            for relation in relations:
                if action == "add_relation":
                    if relation not in candidate.relations:
                        candidate.relations.append(relation)
                elif relation not in candidate.relations:
                    raise ValueError(f"cannot remove absent relation: {relation}")
                else:
                    candidate.relations.remove(relation)
        elif action == "set_marking":
            candidate.marking = Marking.from_dict(op["marking"])
        elif action == "add_event":
            imported = from_dict({"events": [op["event"]], "constraints": []})
            if len(imported.events) != 1 or imported.events[0].parent or imported.events[0].kind:
                raise ValueError("patch add_event supports flat events only")
            candidate.events.extend(imported.events)
        elif action == "update_event":
            ident = op["id"]
            changes = op["changes"]
            if not isinstance(changes, dict) or not changes or set(changes) - {"label", "roles"}:
                raise ValueError("update_event may change only label and roles")
            if "label" in changes and (not isinstance(changes["label"], str) or not changes["label"].strip()):
                raise ValueError("event label must be a nonempty string")
            changes = dict(changes)
            if "roles" in changes:
                roles = changes["roles"]
                if not isinstance(roles, list) or any(not isinstance(role, str) for role in roles):
                    raise ValueError("updated roles must be a list of strings")
                changes["roles"] = tuple(roles)
            if ident not in {e.id for e in candidate.events}:
                raise ValueError("cannot update absent event")
            candidate.events = [replace(e, **changes) if e.id == ident else e for e in candidate.events]
        elif action == "remove_event":
            ident = op["id"]
            if ident not in {e.id for e in candidate.events}:
                raise ValueError(f"cannot remove absent event: {ident}")
            if any(r.source == ident or r.target == ident for r in candidate.relations):
                raise ValueError("remove incident relations explicitly before removing an event")
            if candidate.marking and ident in (candidate.marking.executed | candidate.marking.included | candidate.marking.pending):
                raise ValueError("update marking explicitly before removing an event")
            candidate.events = [e for e in candidate.events if e.id != ident]
        else:
            raise ValueError(f"unknown patch operation: {action}")
    errors = structural_issues(candidate)
    if errors:
        raise ValueError("invalid patch: " + "; ".join(errors))
    if not set(normalize_relations(protected or [])).issubset(candidate.relations):
        raise ValueError("patch violates protected confirmed relations")
    return candidate
