"""Normalized model independent of storage, inference, and execution."""

from dataclasses import dataclass, field
from typing import Any

CORE_TYPES = frozenset({"condition", "response", "milestone", "include", "exclude"})
ALIASES = {"inclusion": "include", "exclusion": "exclude"}


@dataclass(frozen=True)
class Event:
    id: str
    label: str
    roles: tuple[str, ...] = ()
    parent: str | None = None
    kind: str = ""


@dataclass(frozen=True, order=True)
class Relation:
    type: str
    source: str
    target: str
    guard: str = ""
    time: str = ""
    expression: str = ""


@dataclass(frozen=True)
class Marking:
    executed: frozenset[str] = frozenset()
    included: frozenset[str] = frozenset()
    pending: frozenset[str] = frozenset()

    @classmethod
    def from_dict(cls, value: dict) -> "Marking":
        sets = []
        for name in ("executed", "included", "pending"):
            items = value[name]
            if not isinstance(items, list) or any(not isinstance(x, str) for x in items):
                raise ValueError(f"marking.{name} must be a list of event IDs")
            sets.append(frozenset(items))
        return cls(*sets)

    def to_dict(self) -> dict:
        return {k: sorted(getattr(self, k)) for k in ("executed", "included", "pending")}


@dataclass
class Model:
    events: list[Event]
    relations: list[Relation]
    marking: Marking | None = None
    title: str = ""
    unsupported: list[str] = field(default_factory=list)
    expressions: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "events": [{"id": e.id, "label": e.label, "roles": list(e.roles),
                        "parent": e.parent, "kind": e.kind} for e in self.events],
            "constraints": [{"type": r.type, "sourceId": r.source, "targetId": r.target,
                             "guard": r.guard, "time": r.time,
                             "valueExpressionId": r.expression} for r in self.relations],
            "marking": self.marking.to_dict() if self.marking is not None else None,
            "unsupported": list(self.unsupported), "expressions": self.expressions,
        }


def normalize_relations(items: list[dict]) -> list[Relation]:
    result = []
    for item in items:
        kind = ALIASES.get(item["type"], item["type"])
        kinds = ("condition", "milestone") if kind == "pre-condition" else (kind,)
        for normalized in kinds:
            result.append(Relation(normalized, item["sourceId"], item["targetId"],
                                   item.get("guard", ""), item.get("time", ""),
                                   item.get("valueExpressionId", "")))
    return result


def from_dict(data: dict[str, Any]) -> Model:
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        raise ValueError("model must contain an events list")
    if not isinstance(data.get("constraints"), list):
        raise ValueError("model must contain a constraints list")
    events = []
    unsupported = list(data.get("unsupported", []))

    def visit(items: list, parent: str | None = None) -> None:
        for item in items:
            ident = item["id"]
            if not isinstance(ident, str) or not ident:
                raise ValueError("event ID must be a nonempty string")
            roles = item.get("roles", [])
            if isinstance(roles, str):
                roles = [roles] if roles else []
            if not isinstance(roles, list) or any(not isinstance(x, str) for x in roles):
                raise ValueError("roles must be a string or list of strings")
            kind = item.get("event_type", item.get("kind", ""))
            if any(item.get(k) for k in ("computation", "precondition", "eventTypeData", "validationRules")):
                unsupported.append("extended event configuration")
            events.append(Event(ident, item.get("label", ident), tuple(roles),
                                item.get("parent") or parent, kind))
            if item.get("events"):
                visit(item["events"], ident)

    visit(data["events"])
    if data.get("subProcesses"):
        unsupported.append("top-level subprocess definitions")
    value = data.get("marking")
    return Model(events, normalize_relations(data["constraints"]),
                 Marking.from_dict(value) if value is not None else None,
                 data.get("title", ""), unsupported, data.get("expressions", []))


def structural_issues(model: Model) -> list[str]:
    issues = []
    ids = [e.id for e in model.events]
    known = set(ids)
    if len(known) != len(ids):
        issues.append("duplicate event IDs")
    if not ids:
        issues.append("empty event set")
    for e in model.events:
        if e.parent and e.parent not in known:
            issues.append(f"unknown parent: {e.id} -> {e.parent}")
    for r in model.relations:
        if r.source not in known or r.target not in known:
            issues.append(f"unknown relation endpoint: {r.type}({r.source},{r.target})")
    if model.marking:
        unknown = (model.marking.executed | model.marking.included | model.marking.pending) - known
        if unknown:
            issues.append(f"unknown marking IDs: {sorted(unknown)}")
    return issues


def behavior_blockers(model: Model) -> list[str]:
    reasons = structural_issues(model) + list(model.unsupported)
    if model.marking is None:
        reasons.append("missing explicit initial marking")
    if any(e.parent or e.kind for e in model.events):
        reasons.append("nested events, forms, subprocesses, or dynamic effects")
    if any(r.type not in CORE_TYPES for r in model.relations):
        reasons.append("non-core relation types")
    if any(r.guard or r.time or r.expression for r in model.relations):
        reasons.append("guards, timing, or value expressions")
    if model.expressions:
        reasons.append("data expressions")
    inc = {(r.source, r.target) for r in model.relations if r.type == "include"}
    exc = {(r.source, r.target) for r in model.relations if r.type == "exclude"}
    if inc & exc:
        reasons.append("simultaneous include/exclude policy is unspecified")
    return sorted(set(reasons))
